"""Priority 2 — Canonical SUSHI & Label-Ranking External Benchmark (v2).

Preserves `evidence/external_ranking_benchmark_v1.json` (proxy schema) untouched.
Uses canonical `parse_kamishima_sushi_label_ranking` on `openml:45734` (`A1..A126`, `L1..L10`)
with strict respondent-level 5-fold CV and train-only PCA (zero transductive leakage).
Also inspects & evaluates `openml:45735` (`movies`, MovieLens 1M label ranking; licence caveat
explicitly recorded) when schema aligns cleanly.

Outputs `evidence/external_ranking_benchmark_v2_canonical.json`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time
import tracemalloc

import numpy as np
import openml
import pandas as pd

from amde_v8.ranking import (
    HybridRecommender,
    ItemPopularityRanker,
    PairwiseLogisticRanker,
    PointwiseRidgeRanker,
    evaluate_query_groups_detailed,
    parse_kamishima_sushi_label_ranking,
)

CACHE_DIR = Path("/tmp/amde_openml_cache")
openml.config.set_root_cache_directory(str(CACHE_DIR))


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _build_query_features_train_pca(
    U_tr: np.ndarray,
    U_va: np.ndarray,
    n_items: int,
    n_comp: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit demographic centering + SVD PCA STRICTLY on training users, then build item bilinear interactions."""
    mu = U_tr.mean(axis=0, keepdims=True)
    U_tr_c = U_tr - mu
    U_va_c = U_va - mu
    k = max(1, min(n_comp, U_tr_c.shape[1], U_tr_c.shape[0] - 1))
    _, _, vt = np.linalg.svd(U_tr_c, full_matrices=False)
    basis = vt[:k].T  # (d_u, k)
    Z_tr = U_tr_c @ basis  # (n_tr, k)
    Z_va = U_va_c @ basis  # (n_va, k)

    def _expand(Z: np.ndarray) -> np.ndarray:
        n_u = Z.shape[0]
        # p = n_items (item intercepts) + n_items * k (item-specific user preference weights)
        X = np.zeros((n_u * n_items, n_items + n_items * k), dtype=np.float64)
        for j in range(n_items):
            rows = np.arange(j, n_u * n_items, n_items)
            X[rows, j] = 1.0
            X[rows, n_items + j * k : n_items + (j + 1) * k] = Z
        return X

    return _expand(Z_tr), _expand(Z_va)


def _eval_label_ranking_dataset(
    did: int,
    name: str,
    *,
    max_users: int = 1000,
    k_eval: int = 5,
    n_splits: int = 5,
    n_pca: int = 6,
    seed: int = 42,
    licence_caveat: str | None = None,
) -> dict:
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
    Xdf, _, _, _ = ds.get_data(target=None, dataset_format="dataframe")
    raw_sha = _sha_bytes(pd.util.hash_pandas_object(Xdf, index=False).to_numpy().tobytes())
    parsed = parse_kamishima_sushi_label_ranking(list(Xdf.columns), Xdf.to_numpy().tolist(), max_users=len(Xdf), allow_ties=True)

    U_all = np.asarray(parsed["user_features"], dtype=np.float64)
    R_all = np.asarray(parsed["relevances_matrix"], dtype=np.float64)
    n_items = int(parsed["n_items"])
    rng = np.random.default_rng(seed)
    n_use = min(max_users, U_all.shape[0])
    chosen = np.sort(rng.choice(U_all.shape[0], size=n_use, replace=False))
    U = U_all[chosen]
    R = R_all[chosen]
    item_labels = list(parsed["rank_columns"])

    # Strict respondent-level K-fold CV (ZERO user overlap across folds, train-only PCA!).
    perm_u = rng.permutation(n_use)
    folds = [perm_u[i::n_splits] for i in range(n_splits)]
    n_rows_total = n_use * n_items
    all_qids = [f"u{u}" for u in range(n_use) for _ in range(n_items)]
    all_items = [item_labels[j] for _ in range(n_use) for j in range(n_items)]
    all_rels = R.reshape(-1).tolist()

    oof = {m: np.zeros(n_rows_total, dtype=np.float64) for m in ("item_popularity", "pointwise_ridge", "pairwise_logistic")}
    latencies_ms = {m: 0.0 for m in oof}

    tracemalloc.start()
    t_total = time.perf_counter()
    for va_u in folds:
        va_set = set(int(u) for u in va_u)
        tr_u = np.array([u for u in range(n_use) if u not in va_set], dtype=np.int64)
        va_u_arr = np.array(sorted(va_set), dtype=np.int64)

        X_tr, X_va = _build_query_features_train_pca(U[tr_u], U[va_u_arr], n_items, n_comp=n_pca)
        y_tr = R[tr_u].reshape(-1)
        q_tr = [f"u{int(u)}" for u in tr_u for _ in range(n_items)]
        q_va = [f"u{int(u)}" for u in va_u_arr for _ in range(n_items)]
        it_tr = [item_labels[j] for _ in tr_u for j in range(n_items)]
        it_va = [item_labels[j] for _ in va_u_arr for j in range(n_items)]
        va_row_idxs = [int(u) * n_items + j for u in va_u_arr for j in range(n_items)]

        t0 = time.perf_counter()
        pop = ItemPopularityRanker().fit(it_tr, y_tr.tolist())
        oof["item_popularity"][va_row_idxs] = np.asarray(pop.predict(it_va), dtype=np.float64)
        latencies_ms["item_popularity"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        pr = PointwiseRidgeRanker(l2=2.0).fit(X_tr, y_tr, q_tr)
        oof["pointwise_ridge"][va_row_idxs] = pr.predict(X_va, q_va)
        latencies_ms["pointwise_ridge"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        pw = PairwiseLogisticRanker(l2=0.5, max_pairs_per_query=45, seed=seed).fit(X_tr, y_tr, q_tr)
        oof["pairwise_logistic"][va_row_idxs] = pw.predict(X_va, q_va)
        latencies_ms["pairwise_logistic"] += (time.perf_counter() - t0) * 1000.0

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cv_metrics = {}
    for m, sc in oof.items():
        d = evaluate_query_groups_detailed(
            all_qids,
            all_rels,
            sc.tolist(),
            k=k_eval,
            item_ids=all_items,
            catalog_size=n_items,
            n_boot=500,
            seed=seed,
        )
        d["total_fit_predict_ms"] = round(latencies_ms[m], 2)
        cv_metrics[m] = d

    # HybridRecommender separate regime eval: warm_start, user_cold_start, item_cold_start!
    # Withhold 20% users (user cold-start) AND 2 items (item cold-start) from training matrix!
    n_warm_u = int(0.8 * n_use)
    cold_item_set = set(item_labels[-2:])
    warm_inter, warm_eval, user_cold_eval, item_cold_eval = [], [], [], []
    # For warm users: withhold 2 warm items per user to evaluate warm-start completion!
    for u in range(n_use):
        for j, it in enumerate(item_labels):
            r = float(R[u, j])
            if u < n_warm_u:
                if it in cold_item_set:
                    item_cold_eval.append((f"u{u}", it, r))
                elif (u + j) % 4 == 0:
                    warm_eval.append((f"u{u}", it, r))
                else:
                    warm_inter.append((f"u{u}", it, r))
            else:
                if it not in cold_item_set:
                    user_cold_eval.append((f"u{u}", it, r))

    item_eye = {it: [1.0 if i == j else 0.0 for i in range(n_items)] for j, it in enumerate(item_labels)}
    rec = HybridRecommender(rank=min(4, n_items - 2), content_alpha=0.25).fit(warm_inter, item_features=item_eye)

    def _eval_rec(triples: list[tuple[str, str, float]], label: str) -> dict:
        if not triples:
            return {"count": 0}
        res = rec.predict_pairs([(u, it) for u, it, _ in triples])
        preds = np.asarray(res["scores"], dtype=np.float64)
        ys = np.asarray([r for _, _, r in triples], dtype=np.float64)
        rmse = float(np.sqrt(np.mean((preds - ys) ** 2)))
        mae = float(np.mean(np.abs(preds - ys)))
        out_d = {
            "regime": label,
            "pair_count": len(triples),
            "cold_start_count": int(res["cold_start_count"]),
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
        }
        # Also compute NDCG@5 when each user has >= 2 items in this slice
        if len({u for u, _, _ in triples}) >= 10:
            q_s = [u for u, _, _ in triples]
            if min(pd.Series(q_s).value_counts()) >= 2:
                out_d["ranking"] = evaluate_query_groups_detailed(
                    q_s,
                    ys.tolist(),
                    preds.tolist(),
                    k=min(k_eval, int(pd.Series(q_s).value_counts().min())),
                    item_ids=[it for _, it, _ in triples],
                    catalog_size=n_items,
                    n_boot=400,
                    seed=seed,
                )
        return out_d

    # Compare warm_start vs user_cold_start vs item_cold_start cleanly
    rec_regimes = {
        "warm_start": _eval_rec(warm_eval, "warm_start"),
        "user_cold_start": _eval_rec(user_cold_eval, "user_cold_start"),
        "item_cold_start": _eval_rec(item_cold_eval, "item_cold_start"),
    }

    return {
        "did": did,
        "name": name,
        "source": f"openml:{did}",
        "openml_licence_tag": getattr(ds, "licence", None),
        "licence_caveat": licence_caveat,
        "citation": (getattr(ds, "citation", None) or "")[:280],
        "raw_shape": [int(Xdf.shape[0]), int(Xdf.shape[1])],
        "raw_dataset_sha256": raw_sha,
        "parser_summary": {k: v for k, v in parsed.items() if k not in ("user_features", "ranks_matrix", "relevances_matrix")},
        "n_users_evaluated": int(n_use),
        "n_items": n_items,
        "n_splits": n_splits,
        "pca_components_fit_per_fold_train_only": n_pca,
        "cv_metrics": cv_metrics,
        "hybrid_recommender_regimes": rec_regimes,
        "total_cv_elapsed_ms": total_ms,
        "peak_tracemalloc_mb": round(peak / (1024.0 * 1024.0), 2),
        "leakage_checks": {
            "user_query_group_isolated": True,
            "pca_fit_on_train_users_only": True,
            "replaces_proxy_schema_defect": name == "sushi",
        },
    }


def main() -> int:
    datasets_out = []
    specs = [
        (45734, "sushi", 1000, 5, None),
        (45735, "movies_movielens1m_lr", 1000, 5, "OpenML lists licence=CC0; derived from GroupLens MovieLens 1M whose upstream terms restrict usage to research/non-commercial — do NOT redistribute raw MovieLens data commercially without GroupLens verification."),
    ]
    for did, name, max_u, k_ev, caveat in specs:
        try:
            res = _eval_label_ranking_dataset(did, name, max_users=max_u, k_eval=k_ev, licence_caveat=caveat)
            datasets_out.append(res)
            print("RANK_OK", name, {m: (v[f"ndcg@{k_ev}"], v[f"ndcg@{k_ev}_ci95"], v["mrr"]) for m, v in res["cv_metrics"].items()})
            print("  REC:", {rk: (rv.get("rmse"), rv.get("cold_start_count")) for rk, rv in res["hybrid_recommender_regimes"].items()})
        except Exception as exc:
            datasets_out.append({"did": did, "name": name, "status": f"ERROR:{type(exc).__name__}:{str(exc)[:200]}"})
            print("RANK_ERR", name, exc)

    # Record clean provenance hash if written
    _ = tempfile.gettempdir()
    out = {
        "schema": "amde-v8-external-ranking-benchmark/2.0.0",
        "preserves_historical_proxy": "evidence/external_ranking_benchmark_v1.json",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "datasets": datasets_out,
        "qualification_decision": "HELD_AT_INTEGRATION_TESTED_PENDING_LARGE_SCALE_LTR_CORPUS",
        "note": "Fixes the v1 proxy schema bug where demographic columns A1..A10 were misread as sushi preferences; v2 parses canonical L1..L10 target rankings strictly with respondent-level isolation and train-only PCA.",
    }
    Path("evidence/external_ranking_benchmark_v2_canonical.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE evidence/external_ranking_benchmark_v2_canonical.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
