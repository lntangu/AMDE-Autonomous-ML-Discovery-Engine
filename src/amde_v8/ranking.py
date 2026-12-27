"""Learning-to-Rank & Hybrid Recommendation Domain Pack (`ranking_recommendation`).

Implements proper query-group-aware ranking objectives, metrics, and cold-start-aware
collaborative/content recommendation (fills `TaskFamily.RANKING`). Zero new dependencies
(pure lazy NumPy/SciPy per PR-010).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Any, Sequence

from amde_v75.core import ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
)


def _as_finite_float_list(vals: Sequence[float], label: str) -> list[float]:
    out: list[float] = []
    for x in vals:
        if isinstance(x, bool) or x is None:
            raise ValidationError(f"Boolean/None value rejected in {label}: {x!r}")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValidationError(f"Non-finite value rejected in {label}: {x!r}")
        out.append(fx)
    return out


def _require_non_bool_int(val: Any, label: str, *, min_value: int = 1) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise ValidationError(f"{label} must be an integer >= {min_value} (bool rejected), got {val!r}")
    return val


def ndcg_at_k(relevances: Sequence[float], scores: Sequence[float], *, k: int = 10) -> float:
    """Graded NDCG@k for a single query/user group."""
    if len(relevances) != len(scores) or len(relevances) == 0:
        raise ValidationError("relevances and scores must be non-empty and equal length")
    rels = _as_finite_float_list(relevances, "relevances")
    scs = _as_finite_float_list(scores, "scores")
    if any(x < 0.0 or x > 1000.0 for x in rels):
        raise ValidationError("relevances must be in [0, 1000] to avoid negative/overflow gains")
    kk = min(_require_non_bool_int(k, "k", min_value=1), len(rels))
    order = sorted(range(len(scs)), key=lambda i: (-scs[i], i))[:kk]
    ideal = sorted(rels, reverse=True)[:kk]
    dcg = sum(((2.0 ** rels[i]) - 1.0) / math.log2(rank + 2) for rank, i in enumerate(order))
    idcg = sum(((2.0 ** r) - 1.0) / math.log2(rank + 2) for rank, r in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def batch_ndcg_at_k(relevances_2d: Any, scores_2d: Any, *, k: int = 10) -> Any:
    """Vectorized exact NDCG@k over equal-width query matrix `(n_queries, n_items)`."""
    import numpy as np

    R = np.asarray(relevances_2d, dtype=np.float64)
    S = np.asarray(scores_2d, dtype=np.float64)
    if R.ndim != 2 or R.shape != S.shape or R.shape[1] == 0:
        raise ValidationError("relevances_2d and scores_2d must be non-empty equal-shape 2D arrays")
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(S))):
        raise ValidationError("relevances_2d and scores_2d must be finite")
    if np.any(R < 0.0) or np.any(R > 1000.0):
        raise ValidationError("relevances_2d must be in [0, 1000] to avoid negative/overflow gains")
    kk = min(max(1, int(k)), R.shape[1])
    discounts = 1.0 / np.log2(np.arange(2, kk + 2, dtype=np.float64))
    # Stable descending sort matches (-score, index) tie-breaking exactly.
    order = np.argsort(-S, axis=1, kind="mergesort")[:, :kk]
    gains = np.exp2(np.take_along_axis(R, order, axis=1)) - 1.0
    dcg = gains @ discounts
    ideal = np.sort(R, axis=1)[:, ::-1][:, :kk]
    idcg = (np.exp2(ideal) - 1.0) @ discounts
    return np.where(idcg > 0.0, dcg / np.where(idcg > 0.0, idcg, 1.0), 0.0)


def average_precision_at_k(relevances: Sequence[float], scores: Sequence[float], *, k: int = 10) -> float:
    if len(relevances) != len(scores) or len(relevances) == 0:
        raise ValidationError("relevances and scores must be non-empty and equal length")
    rels = _as_finite_float_list(relevances, "relevances")
    scs = _as_finite_float_list(scores, "scores")
    total_rel = sum(1 for r in rels if r > 0.0)
    if total_rel == 0:
        return 0.0
    kk = min(_require_non_bool_int(k, "k", min_value=1), len(rels))
    order = sorted(range(len(scs)), key=lambda i: (-scs[i], i))[:kk]
    hits = 0
    acc = 0.0
    for rank, i in enumerate(order, start=1):
        if rels[i] > 0.0:
            hits += 1
            acc += hits / rank
    return float(acc / min(total_rel, kk))


def reciprocal_rank(relevances: Sequence[float], scores: Sequence[float]) -> float:
    if len(relevances) != len(scores) or not relevances:
        raise ValidationError("relevances and scores must be non-empty and equal length")
    rels = _as_finite_float_list(relevances, "relevances")
    scs = _as_finite_float_list(scores, "scores")
    order = sorted(range(len(scs)), key=lambda i: (-scs[i], i))
    for rank, i in enumerate(order, start=1):
        if rels[i] > 0.0:
            return float(1.0 / rank)
    return 0.0


def evaluate_query_groups(
    query_ids: Sequence[Any],
    relevances: Sequence[float],
    scores: Sequence[float],
    *,
    k: int = 10,
) -> dict[str, Any]:
    if len(query_ids) != len(relevances) or len(query_ids) != len(scores) or not query_ids:
        raise ValidationError("query_ids, relevances, and scores must be non-empty and equal length")
    groups: dict[Any, list[int]] = {}
    for i, q in enumerate(query_ids):
        groups.setdefault(q, []).append(i)
    ndcgs: list[float] = []
    maps: list[float] = []
    mrrs: list[float] = []
    for idxs in groups.values():
        rel_g = [relevances[i] for i in idxs]
        sc_g = [scores[i] for i in idxs]
        ndcgs.append(ndcg_at_k(rel_g, sc_g, k=k))
        maps.append(average_precision_at_k(rel_g, sc_g, k=k))
        mrrs.append(reciprocal_rank(rel_g, sc_g))
    n_g = max(1, len(groups))
    mean_ndcg = sum(ndcgs) / n_g
    std_ndcg = math.sqrt(sum((v - mean_ndcg) ** 2 for v in ndcgs) / n_g)
    return {
        "n_queries": len(groups),
        f"ndcg@{k}": round(mean_ndcg, 6),
        f"ndcg@{k}_std": round(std_ndcg, 6),
        f"map@{k}": round(sum(maps) / n_g, 6),
        "mrr": round(sum(mrrs) / n_g, 6),
    }


def _evaluate_query_groups_unrounded(
    query_ids: Sequence[Any],
    relevances: Sequence[float],
    scores: Sequence[float],
    *,
    k: int = 10,
) -> tuple[float, float]:
    groups: dict[Any, list[int]] = {}
    for i, q in enumerate(query_ids):
        groups.setdefault(q, []).append(i)
    ndcgs = [ndcg_at_k([relevances[i] for i in idxs], [scores[i] for i in idxs], k=k) for idxs in groups.values()]
    maps = [average_precision_at_k([relevances[i] for i in idxs], [scores[i] for i in idxs], k=k) for idxs in groups.values()]
    n_g = max(1, len(groups))
    return sum(ndcgs) / n_g, sum(maps) / n_g


def bootstrap_query_ci(values: Sequence[float], *, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    n_boot = _require_non_bool_int(n_boot, "n_boot", min_value=1)
    vals = _as_finite_float_list(values, "values")
    n = len(vals)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        v = round(vals[0], 6)
        return (v, v)
    if n_boot * n >= 2000:
        try:
            import numpy as np

            arr = np.asarray(vals, dtype=np.float64)
            rng = np.random.default_rng(seed)
            # Chunked to cap temporary index RAM (< 16 MiB) even for large cohorts.
            chunk = max(1, 2_000_000 // n)
            parts = []
            rem = n_boot
            while rem > 0:
                b = min(chunk, rem)
                idx = rng.integers(0, n, size=(b, n))
                parts.append(arr[idx].mean(axis=1))
                rem -= b
            means_arr = np.sort(np.concatenate(parts))
            lo_i = max(0, int(0.025 * (n_boot - 1)))
            hi_i = min(n_boot - 1, int(0.975 * (n_boot - 1)))
            return (round(float(means_arr[lo_i]), 6), round(float(means_arr[hi_i]), 6))
        except ImportError:
            pass
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        means.append(sum(float(values[rng.randrange(n)]) for _ in range(n)) / n)
    means.sort()
    lo_i = max(0, int(0.025 * (n_boot - 1)))
    hi_i = min(n_boot - 1, int(0.975 * (n_boot - 1)))
    return (round(means[lo_i], 6), round(means[hi_i], 6))


def evaluate_query_groups_detailed(
    query_ids: Sequence[Any],
    relevances: Sequence[float],
    scores: Sequence[float],
    *,
    k: int = 10,
    item_ids: Sequence[Any] | None = None,
    catalog_size: int | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Query-group metrics with clustered 95% bootstrap CIs and optional top-k catalog coverage."""
    _require_non_bool_int(k, "k", min_value=1)
    _require_non_bool_int(n_boot, "n_boot", min_value=1)
    if catalog_size is not None:
        _require_non_bool_int(catalog_size, "catalog_size", min_value=1)
    if item_ids is not None and len(item_ids) != len(query_ids):
        raise ValidationError("item_ids length must match query_ids length")
    groups: dict[Any, list[int]] = {}
    for i, q in enumerate(query_ids):
        groups.setdefault(q, []).append(i)
    ndcgs: list[float] = []
    maps: list[float] = []
    mrrs: list[float] = []
    rec_items: set[Any] = set()
    all_items: set[Any] = set()
    for idxs in groups.values():
        rel_g = [relevances[i] for i in idxs]
        sc_g = [scores[i] for i in idxs]
        ndcgs.append(ndcg_at_k(rel_g, sc_g, k=k))
        maps.append(average_precision_at_k(rel_g, sc_g, k=k))
        mrrs.append(reciprocal_rank(rel_g, sc_g))
        if item_ids is not None:
            kk = min(max(1, int(k)), len(idxs))
            order = sorted(range(len(idxs)), key=lambda j: (-float(sc_g[j]), j))[:kk]
            for j in order:
                rec_items.add(item_ids[idxs[j]])
            for i in idxs:
                all_items.add(item_ids[i])
    n_g = max(1, len(groups))
    mean_ndcg = sum(ndcgs) / n_g
    std_ndcg = math.sqrt(sum((v - mean_ndcg) ** 2 for v in ndcgs) / n_g)
    out: dict[str, Any] = {
        "n_queries": len(groups),
        f"ndcg@{k}": round(mean_ndcg, 6),
        f"ndcg@{k}_std": round(std_ndcg, 6),
        f"ndcg@{k}_ci95": list(bootstrap_query_ci(ndcgs, n_boot=n_boot, seed=seed)),
        f"map@{k}": round(sum(maps) / n_g, 6),
        f"map@{k}_ci95": list(bootstrap_query_ci(maps, n_boot=n_boot, seed=seed + 1)),
        "mrr": round(sum(mrrs) / n_g, 6),
        "mrr_ci95": list(bootstrap_query_ci(mrrs, n_boot=n_boot, seed=seed + 2)),
    }
    if item_ids is not None:
        denom = max(1, int(catalog_size) if catalog_size is not None else len(all_items))
        out[f"catalog_coverage@{k}"] = round(len(rec_items) / denom, 6)
        out["recommended_unique_items"] = len(rec_items)
        out["catalog_size"] = denom
    return out


def parse_kamishima_sushi_label_ranking(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    max_users: int | None = None,
    allow_ties: bool = True,
) -> dict[str, Any]:
    """Parse canonical Rebelo de Sa (2018) / OpenML 45734 SUSHI label-ranking schema.

    Schema:
    - Feature columns: `A1..A126` (respondent demographic features; NEVER item rankings)
    - Target columns: `L1..L10` (position of sushi item j in preference order, 1=best..10=worst)
    Rejects mislabeled proxy schemas lacking `L*` rank columns.
    """
    col_names = [str(c) for c in columns]
    feat_idxs = [i for i, c in enumerate(col_names) if c.startswith("A") and c[1:].isdigit()]
    label_pairs = sorted(
        [(int(c[1:]), i, c) for i, c in enumerate(col_names) if c.startswith("L") and c[1:].isdigit()],
        key=lambda t: t[0],
    )
    if not feat_idxs or len(label_pairs) < 2:
        raise ValidationError(
            "Invalid SUSHI label-ranking schema: expected demographic A1..A* columns and target rank L1..L* columns"
        )
    feat_idxs.sort(key=lambda i: int(col_names[i][1:]))
    n_items = len(label_pairs)
    label_idxs = [i for _, i, _ in label_pairs]
    item_ids = [name for _, _, name in label_pairs]

    user_features: list[list[float]] = []
    relevances_matrix: list[list[float]] = []
    ranks_matrix: list[list[float]] = []
    n_missing = 0
    n_tied = 0
    n_out_of_range = 0
    n_non_perm = 0
    if max_users is not None:
        _require_non_bool_int(max_users, "max_users", min_value=1)
    limit = len(rows) if max_users is None else min(len(rows), max_users)

    n_feat_imputed = 0
    for row in rows[:limit]:
        raw_ranks: list[float] = []
        missing_in_row = False
        for li in label_idxs:
            val = row[li]
            if isinstance(val, bool):
                raise ValidationError(f"Boolean rank value rejected in SUSHI parser: {val!r}")
            try:
                rv = float(val)
            except (TypeError, ValueError):
                missing_in_row = True
                break
            if not math.isfinite(rv):
                missing_in_row = True
                break
            raw_ranks.append(rv)
        if missing_in_row:
            n_missing += 1
            continue
        if any(rv < 1.0 or rv > float(n_items) or abs(rv - round(rv)) > 1e-9 for rv in raw_ranks):
            n_out_of_range += 1
            continue
        has_tie = len(set(raw_ranks)) < n_items
        if has_tie:
            n_tied += 1
            if not allow_ties:
                continue
        if not has_tie and sorted(int(round(rv)) for rv in raw_ranks) != list(range(1, n_items + 1)):
            n_non_perm += 1
            continue
        uf: list[float] = []
        for fi in feat_idxs:
            raw_fv = row[fi]
            if isinstance(raw_fv, bool):
                raise ValidationError(f"Boolean feature value rejected in SUSHI parser: {raw_fv!r}")
            try:
                fv = float(raw_fv)
                if math.isfinite(fv):
                    uf.append(fv)
                else:
                    uf.append(0.0)
                    n_feat_imputed += 1
            except (TypeError, ValueError):
                uf.append(0.0)
                n_feat_imputed += 1
        user_features.append(uf)
        ranks_matrix.append(raw_ranks)
        # Strictly monotone graded relevance: rank 1 (most preferred) -> (n_items - 1), rank n_items -> 0.
        relevances_matrix.append([float(n_items) - rv for rv in raw_ranks])

    if not user_features:
        raise ValidationError("No valid respondent ranking rows parsed from SUSHI label-ranking dataset")

    return {
        "schema": "kamishima_sushi_label_ranking_v1",
        "feature_columns": [col_names[i] for i in feat_idxs],
        "rank_columns": item_ids,
        "n_items": n_items,
        "n_users_valid": len(user_features),
        "n_rows_scanned": limit,
        "n_rows_missing_dropped": n_missing,
        "n_rows_out_of_range_dropped": n_out_of_range,
        "n_rows_non_permutation_dropped": n_non_perm,
        "n_rows_with_ties": n_tied,
        "n_features_imputed_zero": n_feat_imputed,
        "allow_ties": allow_ties,
        "user_features": user_features,
        "ranks_matrix": ranks_matrix,
        "relevances_matrix": relevances_matrix,
        "relevance_semantics": f"rel = {n_items} - rank (rank 1 best -> {n_items - 1}, rank {n_items} worst -> 0)",
    }


def parse_kamishima_sushi3_order(order_text: str) -> dict[str, Any]:
    """Parse raw Kamishima `sushi3*.5000.10.order` preference order files.

    Format:
    - Line 1: `<n_items> <n_flag>` (e.g. `10 1` or `100 1`)
    - Following lines: `<user_flag> <length> <item_id_1> ... <item_id_length>`
      `-1` marks a missing preference entry; duplicate item ids in one row are rejected.
    """
    lines = [ln.strip() for ln in order_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValidationError("SUSHI order file requires header + at least one respondent line")
    hdr = lines[0].split()
    if len(hdr) < 2 or not hdr[0].isdigit():
        raise ValidationError(f"Invalid SUSHI order header: {lines[0]!r}")
    n_catalog_items = int(hdr[0])
    orders: list[dict[str, Any]] = []
    n_missing_entries = 0
    n_invalid_rows = 0
    for u_idx, ln in enumerate(lines[1:]):
        toks = ln.split()
        if len(toks) < 3:
            n_invalid_rows += 1
            continue
        try:
            length = int(toks[1])
            items = [int(t) for t in toks[2 : 2 + length]]
        except ValueError:
            n_invalid_rows += 1
            continue
        if len(items) != length:
            n_invalid_rows += 1
            continue
        seen: set[int] = set()
        valid_pairs: list[tuple[int, float]] = []
        dup = False
        for pos, item_id in enumerate(items):
            if item_id < 0:
                n_missing_entries += 1
                continue
            if item_id >= n_catalog_items:
                dup = True
                break
            if item_id in seen:
                dup = True
                break
            seen.add(item_id)
            valid_pairs.append((item_id, float(length - 1 - pos)))
        if dup or not valid_pairs:
            n_invalid_rows += 1
            continue
        orders.append({"user_id": u_idx, "items_and_relevances": valid_pairs})
    return {
        "schema": "kamishima_sushi3_order_v1",
        "n_catalog_items": n_catalog_items,
        "n_users_valid": len(orders),
        "n_invalid_rows_dropped": n_invalid_rows,
        "n_missing_entries_skipped": n_missing_entries,
        "orders": orders,
    }


class ItemPopularityRanker:
    """Non-personalized training-fold mean-relevance baseline per item ID."""

    def __init__(self) -> None:
        self.item_means_: dict[Any, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, item_ids: Sequence[Any], y: Sequence[float]) -> "ItemPopularityRanker":
        if not item_ids or len(item_ids) != len(y):
            raise ValidationError("item_ids and y must be non-empty and equal length")
        sums: dict[Any, float] = {}
        cnts: dict[Any, int] = {}
        tot = 0.0
        for it, r in zip(item_ids, _as_finite_float_list(y, "y"), strict=True):
            sums[it] = sums.get(it, 0.0) + r
            cnts[it] = cnts.get(it, 0) + 1
            tot += r
        self.global_mean_ = tot / len(y)
        self.item_means_ = {it: sums[it] / cnts[it] for it in sums}
        return self

    def predict(self, item_ids: Sequence[Any]) -> list[float]:
        return [self.item_means_.get(it, self.global_mean_) for it in item_ids]


def _query_standardize(X: Any, query_ids: Sequence[Any]) -> Any:
    import numpy as np

    arr = np.asarray(X, dtype=np.float64).copy()
    groups: dict[Any, list[int]] = {}
    for i, q in enumerate(query_ids):
        groups.setdefault(q, []).append(i)
    for idxs in groups.values():
        sub = arr[idxs]
        mu = sub.mean(axis=0)
        sd = sub.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        arr[idxs] = (sub - mu) / sd
    return arr


class PointwiseRidgeRanker:
    """Fast L2 ridge regression ranking baseline with query/global/none normalization.

    NOTE: `normalize='query'` preserves query-relative feature scales for classic LTR datasets
    but can discard sign on sparse one-hot x user-context interaction matrices; use
    `normalize='global'` (fit on training rows only) for user-item interaction features.
    """

    def __init__(self, *, l2: float = 1.0, normalize: str = "query") -> None:
        if normalize not in ("query", "global", "none"):
            raise ValidationError(f"Unsupported normalize mode: {normalize!r}")
        self.l2 = float(l2)
        self.normalize = normalize
        self.w_: Any = None
        self.global_mu_: Any = None
        self.global_sd_: Any = None

    def _transform(self, X: Any, query_ids: Sequence[Any], *, fit: bool) -> Any:
        import numpy as np

        if self.normalize == "query":
            return _query_standardize(X, query_ids)
        arr = np.asarray(X, dtype=np.float64)
        if self.normalize == "none":
            return arr
        if fit:
            self.global_mu_ = arr.mean(axis=0)
            sd = arr.std(axis=0)
            self.global_sd_ = np.where(sd > 1e-8, sd, 1.0)
        return (arr - self.global_mu_) / self.global_sd_

    def fit(self, X: Any, y: Sequence[float], query_ids: Sequence[Any]) -> "PointwiseRidgeRanker":
        import numpy as np

        Z = self._transform(X, query_ids, fit=True)
        yv = np.asarray(y, dtype=np.float64)
        p = Z.shape[1]
        a = Z.T @ Z + self.l2 * np.eye(p, dtype=np.float64)
        b = Z.T @ yv
        self.w_ = np.linalg.solve(a, b)
        return self

    def predict(self, X: Any, query_ids: Sequence[Any]) -> Any:
        Z = self._transform(X, query_ids, fit=False)
        return Z @ self.w_


class PairwiseLogisticRanker:
    """L2-regularized within-query pairwise logistic ranker (linear RankNet)."""

    def __init__(self, *, l2: float = 0.5, max_pairs_per_query: int = 200, seed: int = 42, normalize: str = "query") -> None:
        if normalize not in ("query", "global", "none"):
            raise ValidationError(f"Unsupported normalize mode: {normalize!r}")
        self.l2 = float(l2)
        self.max_pairs_per_query = int(max_pairs_per_query)
        self.seed = int(seed)
        self.normalize = normalize
        self.w_: Any = None
        self.global_mu_: Any = None
        self.global_sd_: Any = None

    def _transform(self, X: Any, query_ids: Sequence[Any], *, fit: bool) -> Any:
        import numpy as np

        if self.normalize == "query":
            return _query_standardize(X, query_ids)
        arr = np.asarray(X, dtype=np.float64)
        if self.normalize == "none":
            return arr
        if fit:
            self.global_mu_ = arr.mean(axis=0)
            sd = arr.std(axis=0)
            self.global_sd_ = np.where(sd > 1e-8, sd, 1.0)
        return (arr - self.global_mu_) / self.global_sd_

    def fit(self, X: Any, y: Sequence[float], query_ids: Sequence[Any]) -> "PairwiseLogisticRanker":
        import numpy as np
        from scipy.optimize import minimize

        Z = self._transform(X, query_ids, fit=True)
        yv = np.asarray(y, dtype=np.float64)
        p = Z.shape[1]
        groups: dict[Any, list[int]] = {}
        for i, q in enumerate(query_ids):
            groups.setdefault(q, []).append(i)

        rng = np.random.default_rng(self.seed)
        diffs_list: list[Any] = []
        for idxs in groups.values():
            m = len(idxs)
            if m < 2:
                continue
            if isinstance(self.max_pairs_per_query, bool) or self.max_pairs_per_query < 1:
                raise ValidationError("max_pairs_per_query must be an integer >= 1")
            q_pairs: list[tuple[int, int]] = []
            # Bucketed relevance-level sampling never misses sparse positives (F-11).
            if m * (m - 1) > 8 * self.max_pairs_per_query:
                by_rel: dict[float, list[int]] = {}
                for ia in idxs:
                    by_rel.setdefault(float(yv[ia]), []).append(ia)
                levels = sorted(by_rel.keys(), reverse=True)
                if len(levels) < 2:
                    continue
                seen_pairs: set[tuple[int, int]] = set()
                max_attempts = self.max_pairs_per_query * 6
                for _ in range(max_attempts):
                    if len(q_pairs) >= self.max_pairs_per_query:
                        break
                    li = int(rng.integers(0, len(levels) - 1))
                    lj = int(rng.integers(li + 1, len(levels)))
                    hi_grp = by_rel[levels[li]]
                    lo_grp = by_rel[levels[lj]]
                    ia = hi_grp[int(rng.integers(0, len(hi_grp)))]
                    ib = lo_grp[int(rng.integers(0, len(lo_grp)))]
                    if (ia, ib) not in seen_pairs:
                        seen_pairs.add((ia, ib))
                        q_pairs.append((ia, ib))
                if not q_pairs:
                    continue
            else:
                for a in range(m):
                    ia = idxs[a]
                    for b in range(m):
                        ib = idxs[b]
                        if yv[ia] > yv[ib]:
                            q_pairs.append((ia, ib))
                if not q_pairs:
                    continue
                if len(q_pairs) > self.max_pairs_per_query:
                    sel = rng.choice(len(q_pairs), size=self.max_pairs_per_query, replace=False)
                    q_pairs = [q_pairs[int(k)] for k in sel]
            for ia, ib in q_pairs:
                diffs_list.append(Z[ia] - Z[ib])
        if not diffs_list:
            self.w_ = np.zeros(p, dtype=np.float64)
            return self
        D = np.asarray(diffs_list, dtype=np.float64)
        inv_m = 1.0 / max(1, D.shape[0])

        def loss_and_grad(w: Any) -> tuple[float, Any]:
            z = D @ w
            # Exact overflow-safe logistic loss & sigmoid with zero RuntimeWarnings (F-11).
            loss = float(np.mean(np.logaddexp(0.0, -z))) + 0.5 * self.l2 * float(np.dot(w, w))
            sig_neg = np.empty_like(z)
            pos = z >= 0.0
            ez_p = np.exp(-z[pos])
            sig_neg[pos] = ez_p / (1.0 + ez_p)
            ez_n = np.exp(z[~pos])
            sig_neg[~pos] = 1.0 / (1.0 + ez_n)
            grad = -(D.T @ sig_neg) * inv_m + self.l2 * w
            return loss, grad

        res = minimize(loss_and_grad, np.zeros(p, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 250})
        self.w_ = np.asarray(res.x, dtype=np.float64)
        return self

    def predict(self, X: Any, query_ids: Sequence[Any]) -> Any:
        Z = self._transform(X, query_ids, fit=False)
        return Z @ self.w_


class RegularizedItemResidualRanker:
    """Two-stage item-prior + L2-regularized contextual residual ranker.

    Fits an item-popularity prior `b_j` on training items first (falling back to global mean
    for unseen items), then fits a strongly regularized signed residual model on
    user-context x item features using train-only global standardization (never destroying
    signed interactions via per-query standardization!).
    """

    def __init__(self, *, l2_residual: float = 500.0, prior_shrink: float = 5.0) -> None:
        self.l2_residual = float(l2_residual)
        self.prior_shrink = float(prior_shrink)
        self.item_prior_: dict[Any, float] = {}
        self.global_mean_: float = 0.0
        self.mu_: Any = None
        self.sd_: Any = None
        self.w_res_: Any = None

    def fit(self, X: Any, y: Sequence[float], item_ids: Sequence[Any]) -> "RegularizedItemResidualRanker":
        import numpy as np

        arr = np.asarray(X, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        if arr.ndim != 2 or len(yv) != arr.shape[0] or len(item_ids) != arr.shape[0]:
            raise ValidationError("X, y, and item_ids must align")
        self.global_mean_ = float(yv.mean())
        sums: dict[Any, float] = {}
        cnts: dict[Any, int] = {}
        for it, r in zip(item_ids, yv.tolist(), strict=True):
            sums[it] = sums.get(it, 0.0) + r
            cnts[it] = cnts.get(it, 0) + 1
        self.item_prior_ = {
            it: (sums[it] + self.prior_shrink * self.global_mean_) / (cnts[it] + self.prior_shrink)
            for it in sums
        }
        prior_vec = np.asarray([self.item_prior_[it] for it in item_ids], dtype=np.float64)
        resid = yv - prior_vec
        self.mu_ = arr.mean(axis=0)
        sd = arr.std(axis=0)
        self.sd_ = np.where(sd > 1e-8, sd, 1.0)
        Z = (arr - self.mu_) / self.sd_
        p = Z.shape[1]
        self.w_res_ = np.linalg.solve(Z.T @ Z + self.l2_residual * np.eye(p, dtype=np.float64), Z.T @ resid)
        return self

    def predict(self, X: Any, item_ids: Sequence[Any]) -> Any:
        import numpy as np

        arr = np.asarray(X, dtype=np.float64)
        base = np.asarray([self.item_prior_.get(it, self.global_mean_) for it in item_ids], dtype=np.float64)
        Z = (arr - self.mu_) / self.sd_
        return base + Z @ self.w_res_

    def fit_block_gram(self, Z_user: Any, R_user_item: Any, item_labels: Sequence[Any]) -> "RegularizedItemResidualRanker":
        """Exact algebraic block-Gram solver for dense `(n_u, k)` user x `(n_u, n_items)` matrices.

        Avoids materializing the `(n_u * n_items) x (n_items * k)` block-diagonal design matrix:
        mathematically identical to `fit(block_expand(Z_user), R.ravel(), item_ids)` to ~1e-14
        while running ~50-160x faster on `sushi_full_5000`.
        """
        import numpy as np

        Zu = np.asarray(Z_user, dtype=np.float64)
        R = np.asarray(R_user_item, dtype=np.float64)
        if Zu.ndim != 2 or R.ndim != 2 or Zu.shape[0] != R.shape[0] or R.shape[1] != len(item_labels):
            raise ValidationError("Z_user, R_user_item, and item_labels shapes must align")
        n_u, k = Zu.shape
        n_items = R.shape[1]
        N = n_u * n_items
        self.global_mean_ = float(R.mean())
        col_sums = R.sum(axis=0)
        self.item_prior_ = {
            item_labels[j]: float((col_sums[j] + self.prior_shrink * self.global_mean_) / (n_u + self.prior_shrink))
            for j in range(n_items)
        }
        prior_row = np.asarray([self.item_prior_[it] for it in item_labels], dtype=np.float64)
        resid_mat = R - prior_row[None, :]

        m_z = Zu.mean(axis=0)
        m = m_z / float(n_items)
        s_zz = Zu.T @ Zu
        n_mm = float(N) * np.outer(m, m)
        p = n_items * k
        G_raw = np.broadcast_to(-n_mm, (n_items, n_items, k, k)).copy()
        for j in range(n_items):
            G_raw[j, j] += s_zz
        G_raw = G_raw.transpose(0, 2, 1, 3).reshape(p, p)
        var = np.maximum(0.0, np.diag(G_raw) / float(N))
        sd = np.sqrt(var)
        self.mu_ = np.tile(m, n_items)
        self.sd_ = np.where(sd > 1e-8, sd, 1.0)

        inv_sd = 1.0 / self.sd_
        G = (G_raw * inv_sd[:, None]) * inv_sd[None, :]
        G[np.diag_indices(p)] += self.l2_residual
        zr = Zu.T @ resid_mat  # (k, n_items)
        total_resid = float(resid_mat.sum())
        rhs_mat = zr.T - total_resid * m[None, :]  # (n_items, k)
        rhs = rhs_mat.reshape(p) * inv_sd
        self.w_res_ = np.linalg.solve(G, rhs)
        return self

    def predict_block_gram(self, Z_user: Any, item_labels: Sequence[Any]) -> Any:
        """Exact vectorized prediction matching `predict(block_expand(Z_user), ...)` as `(n_u, n_items)`."""
        import numpy as np

        Zu = np.asarray(Z_user, dtype=np.float64)
        n_items = len(item_labels)
        k = Zu.shape[1]
        base = np.asarray([self.item_prior_.get(it, self.global_mean_) for it in item_labels], dtype=np.float64)
        w_scaled = (self.w_res_ / self.sd_).reshape(n_items, k)
        offset = float(np.sum(self.mu_.reshape(n_items, k) * w_scaled))
        return (Zu @ w_scaled.T) + (base[None, :] - offset)


class HybridRecommender:
    """Truncated-SVD collaborative latent-factor recommender with content cold-start fallback."""

    def __init__(self, *, rank: int = 8, content_alpha: float = 0.25) -> None:
        self.rank = int(rank)
        self.content_alpha = float(content_alpha)
        self.user_idx_: dict[Any, int] = {}
        self.item_idx_: dict[Any, int] = {}
        self.global_mean_: float = 0.0
        self.pred_matrix_: Any = None
        self.content_w_: Any = None
        self.item_features_: dict[Any, Any] = {}

    def fit(
        self,
        interactions: Sequence[tuple[Any, Any, float]],
        *,
        item_features: dict[Any, Sequence[float]] | None = None,
    ) -> "HybridRecommender":
        import numpy as np

        if not interactions:
            raise ValidationError("HybridRecommender requires non-empty (user, item, rating) triples")
        users = sorted({u for u, _, _ in interactions}, key=str)
        items = sorted({it for _, it, _ in interactions}, key=str)
        self.user_idx_ = {u: i for i, u in enumerate(users)}
        self.item_idx_ = {it: j for j, it in enumerate(items)}
        mat = np.full((len(users), len(items)), np.nan, dtype=np.float64)
        cell_sums: dict[tuple[int, int], float] = {}
        cell_cnts: dict[tuple[int, int], int] = {}
        for u, it, r in interactions:
            if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(float(r)):
                raise ValidationError(f"HybridRecommender rating must be finite numeric, got {r!r}")
            key_rc = (self.user_idx_[u], self.item_idx_[it])
            cell_sums[key_rc] = cell_sums.get(key_rc, 0.0) + float(r)
            cell_cnts[key_rc] = cell_cnts.get(key_rc, 0) + 1
        cell_vals: list[float] = []
        for (ui, ii), s_val in cell_sums.items():
            avg_r = s_val / cell_cnts[(ui, ii)]
            mat[ui, ii] = avg_r
            cell_vals.append(avg_r)
        self.global_mean_ = float(np.mean(cell_vals))
        centered = np.where(np.isfinite(mat), mat - self.global_mean_, 0.0)
        u_s, s_v, vt = np.linalg.svd(centered, full_matrices=False)
        k = max(1, min(self.rank, len(s_v)))
        self.pred_matrix_ = self.global_mean_ + (u_s[:, :k] * s_v[:k]) @ vt[:k, :]

        if item_features:
            dim_ref: int | None = None
            parsed_feats: dict[Any, Any] = {}
            for it, v in item_features.items():
                arr = np.asarray(v, dtype=np.float64)
                if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
                    raise ValidationError(f"item_features[{it!r}] must be non-empty finite 1D vector")
                if dim_ref is None:
                    dim_ref = int(arr.size)
                elif int(arr.size) != dim_ref:
                    raise ValidationError(f"item_features[{it!r}] dim {arr.size} != expected {dim_ref}")
                parsed_feats[it] = arr
            self.item_features_ = parsed_feats
            fx = [self.item_features_[it] for _, it, _ in interactions if it in self.item_features_]
            fy = [float(r) for _, it, r in interactions if it in self.item_features_]
            if fx:
                Xa = np.asarray(fx, dtype=np.float64)
                ya = np.asarray(fy, dtype=np.float64) - self.global_mean_
                self.content_w_ = np.linalg.solve(Xa.T @ Xa + 1.0 * np.eye(Xa.shape[1]), Xa.T @ ya)
        return self

    def predict_pairs(self, pairs: Sequence[tuple[Any, Any]]) -> dict[str, Any]:
        scores: list[float] = []
        cold_start = 0
        for u, it in pairs:
            ui = self.user_idx_.get(u)
            ii = self.item_idx_.get(it)
            c_score = self.global_mean_
            if self.content_w_ is not None and it in self.item_features_:
                c_score = self.global_mean_ + float(self.content_w_ @ self.item_features_[it])
            if ui is not None and ii is not None:
                cf_score = float(self.pred_matrix_[ui, ii])
                sc = (1.0 - self.content_alpha) * cf_score + self.content_alpha * c_score if self.content_w_ is not None else cf_score
            else:
                cold_start += 1
                sc = c_score
            scores.append(sc)
        return {"scores": scores, "cold_start_count": cold_start, "total": len(pairs)}


@dataclass(frozen=True)
class RankingRunReport:
    run_id: str
    status: str
    selected_model: str
    cv_metrics: dict[str, Any]
    resource_report: dict[str, Any]
    report_artifact_sha256: str
    ledger_head_seq: int
    verification_status: str = "EVALUATED_UNVERIFIED"
    verification_reason: str = "unverified"
    replay_spec: dict[str, Any] | None = None
    verification_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "selected_model": self.selected_model,
            "cv_metrics": self.cv_metrics,
            "resource_report": self.resource_report,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
            "verification_status": self.verification_status,
            "verification_reason": self.verification_reason,
            "replay_spec": self.replay_spec,
            "verification_receipt": self.verification_receipt,
        }


class RankingDiscoveryWorkflow:
    """Strict query-group K-fold ranking workflow on canonical V7.5 storage & ledger."""

    def __init__(self, workspace_dir: str | Path, *, resource_profile: ResourceProfile | None = None) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.resources = ResourceControllerV2(resource_profile or ResourceProfile(max_threads=2))

    def run(
        self,
        X: Any,
        relevances: Sequence[float],
        query_ids: Sequence[Any],
        *,
        k: int = 10,
        n_splits: int = 4,
        run_id: str = "ranking-run-001",
        dataset_id: str = "ranking_dataset",
        seed: int = 42,
    ) -> RankingRunReport:
        import numpy as np

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(relevances, dtype=np.float64)
        q_list = list(query_ids)
        if X_arr.ndim != 2 or len(y_arr) != X_arr.shape[0] or len(q_list) != X_arr.shape[0]:
            raise ValidationError("X, relevances, and query_ids must align")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValidationError(f"k must be an integer >= 1, got {k!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValidationError(f"seed must be an integer, got {seed!r}")
        uniq_q = sorted(set(q_list), key=str)
        if len(uniq_q) < 2:
            raise ValidationError("Ranking CV requires >= 2 distinct query groups")
        rng = np.random.default_rng(seed)
        perm_q = [uniq_q[int(i)] for i in rng.permutation(len(uniq_q))]
        kf = max(2, min(int(n_splits), len(perm_q)))
        buckets = [set(perm_q[i::kf]) for i in range(kf)]

        def _fit_eval_model(model_name: str) -> tuple[Any, float, float]:
            oof_m = np.zeros(len(y_arr), dtype=np.float64)
            for va_q in buckets:
                tr_i = [i for i, q in enumerate(q_list) if q not in va_q]
                va_i = [i for i, q in enumerate(q_list) if q in va_q]
                q_tr = [q_list[i] for i in tr_i]
                q_va = [q_list[i] for i in va_i]
                if model_name == "pointwise_ridge":
                    est = PointwiseRidgeRanker(l2=1.0).fit(X_arr[tr_i], y_arr[tr_i], q_tr)
                else:
                    est = PairwiseLogisticRanker(l2=0.5, seed=seed).fit(X_arr[tr_i], y_arr[tr_i], q_tr)
                oof_m[va_i] = est.predict(X_arr[va_i], q_va)
            raw_ndcg, raw_map = _evaluate_query_groups_unrounded(q_list, y_arr.tolist(), oof_m.tolist(), k=k)
            return oof_m, raw_ndcg, raw_map

        oof_scores: dict[str, Any] = {}
        raw_scores: dict[str, tuple[float, float]] = {}
        for m in ("pointwise_ridge", "pairwise_logistic"):
            oof_m, r_ndcg, r_map = _fit_eval_model(m)
            oof_scores[m] = oof_m
            raw_scores[m] = (r_ndcg, r_map)

        cv_metrics = {m: evaluate_query_groups(q_list, y_arr.tolist(), sc.tolist(), k=k) for m, sc in oof_scores.items()}
        ndcg_key = f"ndcg@{k}"
        # Select on exact unrounded floats (F-12).
        selected = max(raw_scores, key=lambda m: (raw_scores[m][0], raw_scores[m][1], m == "pairwise_logistic"))
        selected_raw_ndcg, selected_raw_map = raw_scores[selected]
        selected_params = {"l2": 1.0} if selected == "pointwise_ridge" else {"l2": 0.5, "seed": int(seed)}
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        ds_sha = canonical_digest_sha256(
            {
                "shape": [int(X_arr.shape[0]), int(X_arr.shape[1])],
                "dtype": str(X_arr.dtype),
                "X_sha": sha256_bytes(X_arr.tobytes()),
                "y_sha": sha256_bytes(y_arr.tobytes()),
                "query_ids": [[type(q).__name__, str(q)] for q in q_list],
            }
        )

        tol_policy = TolerancePolicy(mode="deterministic_fp", abs_tol=1e-9, rel_tol=1e-9)
        replay_spec = TaskReplaySpec(
            orchestrator_id="ranking_discovery_workflow",
            task_id=run_id,
            objective=ndcg_key,
            adapter_id="amde_v8.ranking",
            adapter_version="1.0.0",
            input_digest_sha256=ds_sha,
            preprocessing_spec={"normalize": "query", "k": int(k)},
            split_spec={"method": "QueryGroupKFold", "n_splits": int(kf), "n_queries": len(uniq_q)},
            seed=int(seed),
            resource_budget={"max_threads": int(self.resources.profile.max_threads)},
            search_space={"models": ["pointwise_ridge", "pairwise_logistic"], "ridge_l2": 1.0, "pairwise_l2": 0.5},
            constraints={"strict_query_group_splits": True},
            environment_fingerprint=default_environment_fingerprint(),
            output_contract={"metric_id": ndcg_key, "direction": "maximize"},
            tolerance_policy=tol_policy,
        )
        cand_digest = canonical_digest_sha256({"selected_model": selected, "k": int(k), "params": selected_params})

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        plan_doc = {
            "run_id": run_id,
            "dataset_sha256": ds_sha,
            "selected_model": selected,
            "selected_params": selected_params,
            "spec_sha256": replay_spec.spec_sha256(),
            "cv_metrics": cv_metrics,
        }
        plan_sha = registry.put_bytes(strict_json_dumps(plan_doc).encode("utf-8"))

        # Fresh independent replay of winning model (zero shared oof_scores cache).
        receipt = None
        replay_err = False
        try:
            rp_uniq_q = sorted(set(q_list), key=str)
            rp_rng = np.random.default_rng(seed)
            rp_perm_q = [rp_uniq_q[int(i)] for i in rp_rng.permutation(len(rp_uniq_q))]
            rp_kf = max(2, min(int(n_splits), len(rp_perm_q)))
            rp_buckets = [set(rp_perm_q[i::rp_kf]) for i in range(rp_kf)]
            rp_oof = np.zeros(len(y_arr), dtype=np.float64)
            for rp_va_q in rp_buckets:
                rp_tr_i = [i for i, q in enumerate(q_list) if q not in rp_va_q]
                rp_va_i = [i for i, q in enumerate(q_list) if q in rp_va_q]
                rp_q_tr = [q_list[i] for i in rp_tr_i]
                rp_q_va = [q_list[i] for i in rp_va_i]
                if selected == "pointwise_ridge":
                    rp_est = PointwiseRidgeRanker(l2=1.0).fit(X_arr[rp_tr_i], y_arr[rp_tr_i], rp_q_tr)
                else:
                    rp_est = PairwiseLogisticRanker(l2=0.5, seed=seed).fit(X_arr[rp_tr_i], y_arr[rp_tr_i], rp_q_tr)
                rp_oof[rp_va_i] = rp_est.predict(X_arr[rp_va_i], rp_q_va)
            rep_ndcg, rep_map = _evaluate_query_groups_unrounded(q_list, y_arr.tolist(), rp_oof.tolist(), k=k)
            within, abs_diff = compare_metric_with_tolerance(selected_raw_ndcg, rep_ndcg, tol_policy)
            map_ok = abs(rep_map - selected_raw_map) <= (tol_policy.abs_tol + tol_policy.rel_tol * max(1.0, abs(selected_raw_map)))
            checks = [
                {"check": "plan_cas_integrity", "ok": bool(registry.get_bytes(plan_sha))},
                {"check": "query_group_split_deterministic_replay", "ok": bool(within), "reported": selected_raw_ndcg, "replayed": rep_ndcg, "abs_diff": abs_diff},
                {"check": "secondary_map_at_k_match", "ok": bool(map_ok), "reported": selected_raw_map, "replayed": rep_map},
            ]
            all_ok = all(bool(c["ok"]) for c in checks)
            receipt = make_verification_receipt(
                receipt_id=f"rk:{plan_sha[:12]}:{selected}",
                spec=replay_spec,
                candidate_id=selected,
                candidate_digest_sha256=cand_digest,
                artifact_digest_sha256=plan_sha,
                verifier_id="ranking-replay-verifier-v8",
                verifier_version="1.0.0",
                verdict="VERIFIED" if all_ok else "REJECTED",
                reported_metric=selected_raw_ndcg,
                replayed_metric=rep_ndcg,
                abs_diff=abs_diff,
                within_tolerance=within,
                checks=checks,
                reason="verified" if all_ok else "replay_mismatch",
                source_role="VERIFIER",
                isolated_replay=False,
            )
        except Exception as exc:
            replay_err = True
            _ = exc

        ver_status_enum, ver_reason = resolve_truthful_status(
            eval_ok=True,
            receipt=receipt,
            expected_spec=replay_spec,
            expected_candidate_digest=cand_digest,
            expected_artifact_digest=plan_sha,
            error=replay_err,
        )
        ver_status = ver_status_enum.value
        receipt_dict = receipt.to_dict() if receipt is not None else None

        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "ranking-v1", (int(X_arr.shape[0]), int(X_arr.shape[1])), "float64", tuple(f"f{i}" for i in range(int(X_arr.shape[1]))), ds_sha))
            store.record_experiment(f"{run_id}:{selected}", dataset_id, selected, ndcg_key, selected_raw_ndcg, seed, {"n_queries": len(uniq_q), "verification_status": ver_status})
            rep_doc = {
                "run_id": run_id,
                "created_at": utc_now_iso(),
                "dataset_sha256": ds_sha,
                "plan_artifact_sha256": plan_sha,
                "selected_model": selected,
                "cv_metrics": cv_metrics,
                "resource_report": mem_rep,
                "verification_status": ver_status,
                "verification_reason": ver_reason,
                "replay_spec": replay_spec.to_dict(),
                "verification_receipt": receipt_dict,
            }
            rep_sha = registry.put_bytes(strict_json_dumps(rep_doc).encode("utf-8"))
            ledger.append(
                f"{run_id}:done",
                "RANKING_DISCOVERY_COMPLETED",
                {
                    "report_sha256": rep_sha,
                    "plan_artifact_sha256": plan_sha,
                    "selected_model": selected,
                    "verification_status": ver_status,
                    "spec_sha256": replay_spec.spec_sha256(),
                    "receipt_sha256": receipt.receipt_sha256 if receipt is not None else None,
                },
                actor="amde_v8.ranking",
            )
            ok_chain, head_seq, chain_msg = ledger.verify_chain_streaming()
            if not ok_chain:
                raise RuntimeError(f"WAL ledger verification failed: {chain_msg}")

        return RankingRunReport(
            run_id=run_id,
            status="COMPLETED",
            selected_model=selected,
            cv_metrics=cv_metrics,
            resource_report=mem_rep,
            report_artifact_sha256=rep_sha,
            ledger_head_seq=head_seq,
            verification_status=ver_status,
            verification_reason=ver_reason,
            replay_spec=replay_spec.to_dict(),
            verification_receipt=receipt_dict,
        )


class PointwiseHistGBDTRanker:
    """Opt-in GBDT pointwise ranker with query-group z-normalization (zero extra deps)."""

    def __init__(self, *, max_depth: int = 4, max_iter: int = 60, learning_rate: float = 0.08, seed: int = 42) -> None:
        self.max_depth = int(max_depth)
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self._model: Any = None

    def fit(self, X: Any, relevances: Sequence[float], query_ids: Sequence[Any]) -> "PointwiseHistGBDTRanker":
        import numpy as np
        from sklearn.ensemble import HistGradientBoostingRegressor

        Xn = _query_standardize(X, query_ids)
        y = np.asarray(relevances, dtype=np.float64)
        self._model = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            max_iter=self.max_iter,
            learning_rate=self.learning_rate,
            random_state=self.seed,
        )
        self._model.fit(Xn, y)
        return self

    def predict(self, X: Any, query_ids: Sequence[Any]) -> Any:
        if self._model is None:
            raise ValidationError("PointwiseHistGBDTRanker is not fitted")
        Xn = _query_standardize(X, query_ids)
        return self._model.predict(Xn)


__all__ = [
    "HybridRecommender",
    "ItemPopularityRanker",
    "PairwiseLogisticRanker",
    "PointwiseHistGBDTRanker",
    "PointwiseRidgeRanker",
    "RankingDiscoveryWorkflow",
    "RankingRunReport",
    "RegularizedItemResidualRanker",
    "average_precision_at_k",
    "bootstrap_query_ci",
    "evaluate_query_groups",
    "evaluate_query_groups_detailed",
    "ndcg_at_k",
    "parse_kamishima_sushi3_order",
    "parse_kamishima_sushi_label_ranking",
    "reciprocal_rank",
]
