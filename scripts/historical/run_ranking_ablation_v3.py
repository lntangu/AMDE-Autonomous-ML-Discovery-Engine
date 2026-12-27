"""Priority 5 — Ranking Normalization Bug Fix & Residual Ranker Ablation (v3).

Preserves `evidence/external_ranking_benchmark_v1.json` (proxy) and
`evidence/external_ranking_benchmark_v2_canonical.json` untouched!
Tests the exact hypothesis discovered after v2: `_query_standardize` discards sign on
sparse `item_eye x user_PCA` interaction matrices. Compares on full canonical `sushi`
(5,000 respondents x 10 items) and `movies_movielens1m_lr` (GroupLens caveat):
- `item_popularity` (non-personalized baseline)
- `pointwise_ridge_query` (v2 buggy normalization for interactions)
- `pointwise_ridge_global` (train-only global standardization, preserves sign!)
- `pairwise_logistic_global` (train-only global standardization)
- `item_residual_ridge` (`RegularizedItemResidualRanker` with inner-CV-free fixed shrinkage prior)

Reports exact NDCG@5, 95% clustered CI, AND **paired** query-level ΔNDCG@5 vs `item_popularity`
with 95% bootstrap CI!

Outputs `evidence/external_ranking_ablation_v3.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import time

import numpy as np
import openml

from amde_v8.ranking import (
    ItemPopularityRanker,
    PairwiseLogisticRanker,
    PointwiseRidgeRanker,
    RegularizedItemResidualRanker,
    bootstrap_query_ci,
    evaluate_query_groups_detailed,
    ndcg_at_k,
    parse_kamishima_sushi_label_ranking,
)

openml.config.set_root_cache_directory("/tmp/amde_openml_cache")


def _expand_train_pca(U_tr: np.ndarray, U_va: np.ndarray, n_items: int, n_comp: int = 12) -> tuple[np.ndarray, np.ndarray]:
    mu = U_tr.mean(axis=0, keepdims=True)
    U_tr_c, U_va_c = U_tr - mu, U_va - mu
    k = max(1, min(n_comp, U_tr_c.shape[1], U_tr_c.shape[0] - 1))
    _, _, vt = np.linalg.svd(U_tr_c, full_matrices=False)
    Z_tr, Z_va = U_tr_c @ vt[:k].T, U_va_c @ vt[:k].T

    def _ex(Z: np.ndarray) -> np.ndarray:
        n_u = Z.shape[0]
        X = np.zeros((n_u * n_items, n_items + n_items * k), dtype=np.float64)
        for j in range(n_items):
            rows = np.arange(j, n_u * n_items, n_items)
            X[rows, j] = 1.0
            X[rows, n_items + j * k : n_items + (j + 1) * k] = Z
        return X

    return _ex(Z_tr), _ex(Z_va)


def _eval_dataset(did: int, name: str, *, max_users: int, n_pca: int = 12, k_eval: int = 5, n_splits: int = 5, seed: int = 42, caveat: str | None = None) -> dict:
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False)
    Xdf, _, _, _ = ds.get_data(target=None, dataset_format="dataframe")
    parsed = parse_kamishima_sushi_label_ranking(list(Xdf.columns), Xdf.to_numpy().tolist(), max_users=len(Xdf), allow_ties=True)
    U_all = np.asarray(parsed["user_features"], dtype=np.float64)
    R_all = np.asarray(parsed["relevances_matrix"], dtype=np.float64)
    n_items = int(parsed["n_items"])
    item_labels = list(parsed["rank_columns"])
    rng = np.random.default_rng(seed)
    n_use = min(max_users, U_all.shape[0])
    chosen = np.sort(rng.choice(U_all.shape[0], size=n_use, replace=False))
    U, R = U_all[chosen], R_all[chosen]

    perm_u = rng.permutation(n_use)
    folds = [perm_u[i::n_splits] for i in range(n_splits)]
    models = ("item_popularity", "pointwise_ridge_query", "pointwise_ridge_global", "pairwise_logistic_global", "item_residual_ridge")
    oof = {m: np.zeros(n_use * n_items, dtype=np.float64) for m in models}
    ms_by_m = {m: 0.0 for m in models}

    for va_u in folds:
        va_set = set(int(u) for u in va_u)
        tr_u = np.array([u for u in range(n_use) if u not in va_set], dtype=np.int64)
        va_arr = np.array(sorted(va_set), dtype=np.int64)
        X_tr, X_va = _expand_train_pca(U[tr_u], U[va_arr], n_items, n_comp=n_pca)
        y_tr = R[tr_u].reshape(-1)
        q_tr = [f"u{int(u)}" for u in tr_u for _ in range(n_items)]
        q_va = [f"u{int(u)}" for u in va_arr for _ in range(n_items)]
        it_tr = [item_labels[j] for u in tr_u for j in range(n_items)]
        it_va = [item_labels[j] for u in va_arr for j in range(n_items)]
        va_rows = [int(u) * n_items + j for u in va_arr for j in range(n_items)]

        t0 = time.perf_counter()
        oof["item_popularity"][va_rows] = np.asarray(ItemPopularityRanker().fit(it_tr, y_tr.tolist()).predict(it_va), dtype=np.float64)
        ms_by_m["item_popularity"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        oof["pointwise_ridge_query"][va_rows] = PointwiseRidgeRanker(l2=2.0, normalize="query").fit(X_tr, y_tr, q_tr).predict(X_va, q_va)
        ms_by_m["pointwise_ridge_query"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        oof["pointwise_ridge_global"][va_rows] = PointwiseRidgeRanker(l2=200.0, normalize="global").fit(X_tr, y_tr, q_tr).predict(X_va, q_va)
        ms_by_m["pointwise_ridge_global"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        # Keep pairwise sample bounded for speed on 5,000-user full sushi
        oof["pairwise_logistic_global"][va_rows] = PairwiseLogisticRanker(l2=0.1, max_pairs_per_query=20, seed=seed, normalize="global").fit(X_tr, y_tr, q_tr).predict(X_va, q_va)
        ms_by_m["pairwise_logistic_global"] += (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        oof["item_residual_ridge"][va_rows] = RegularizedItemResidualRanker(l2_residual=1000.0, prior_shrink=5.0).fit(X_tr, y_tr, it_tr).predict(X_va, it_va)
        ms_by_m["item_residual_ridge"] += (time.perf_counter() - t0) * 1000.0

    all_q = [f"u{u}" for u in range(n_use) for _ in range(n_items)]
    all_it = [item_labels[j] for _ in range(n_use) for j in range(n_items)]
    all_rel = R.reshape(-1).tolist()

    # Paired per-user NDCG@k deltas vs item_popularity baseline!
    pop_per_u = [ndcg_at_k(R[u].tolist(), oof["item_popularity"][u * n_items : (u + 1) * n_items].tolist(), k=k_eval) for u in range(n_use)]
    metrics = {}
    for m in models:
        det = evaluate_query_groups_detailed(all_q, all_rel, oof[m].tolist(), k=k_eval, item_ids=all_it, catalog_size=n_items, n_boot=500, seed=seed)
        det["fit_predict_ms_total"] = round(ms_by_m[m], 2)
        if m != "item_popularity":
            m_per_u = [ndcg_at_k(R[u].tolist(), oof[m][u * n_items : (u + 1) * n_items].tolist(), k=k_eval) for u in range(n_use)]
            deltas = [a - b for a, b in zip(m_per_u, pop_per_u, strict=True)]
            det["paired_delta_ndcg_vs_popularity"] = round(sum(deltas) / n_use, 6)
            det["paired_delta_ci95"] = list(bootstrap_query_ci(deltas, n_boot=500, seed=seed + 9))
            det["win_loss_tie_vs_popularity"] = [
                sum(1 for d in deltas if d > 1e-9),
                sum(1 for d in deltas if d < -1e-9),
                sum(1 for d in deltas if abs(d) <= 1e-9),
            ]
        metrics[m] = det
    return {
        "did": did,
        "name": name,
        "n_users_evaluated": n_use,
        "n_items": n_items,
        "n_pca_train_only": n_pca,
        "licence_caveat": caveat,
        "metrics": metrics,
    }


def main() -> int:
    results = [
        _eval_dataset(45734, "sushi_full_5000", max_users=5000, n_pca=16),
        _eval_dataset(45735, "movies_movielens1m_lr", max_users=1000, n_pca=10, caveat="OpenML lists CC0; upstream GroupLens MovieLens 1M restricts commercial redistribution."),
    ]
    for r in results:
        print("===", r["name"], "n_u=", r["n_users_evaluated"], "===")
        for m, v in r["metrics"].items():
            print(f"  {m:26s} ndcg@5={v['ndcg@5']:.5f} delta={v.get('paired_delta_ndcg_vs_popularity')} ci={v.get('paired_delta_ci95')} wlt={v.get('win_loss_tie_vs_popularity')} cov={v['catalog_coverage@5']:.3f} ms={v['fit_predict_ms_total']:.0f}")
    out = {
        "schema": "amde-v8-external-ranking-ablation/3.0.0",
        "preserves": [
            "evidence/external_ranking_benchmark_v1.json",
            "evidence/external_ranking_benchmark_v2_canonical.json",
        ],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "results": results,
    }
    Path("evidence/external_ranking_ablation_v3.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("WROTE evidence/external_ranking_ablation_v3.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
