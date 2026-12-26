"""Learning-to-Rank & Hybrid Recommendation Domain Pack (`ranking_recommendation`).

Implements proper query-group-aware ranking objectives, metrics, and cold-start-aware
collaborative/content recommendation (fills `TaskFamily.RANKING`). Zero new dependencies
(pure lazy NumPy/SciPy per PR-010).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

from amde_v75.core import ValidationError, strict_json_dumps, utc_now_iso
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2, ResourceProfile


def ndcg_at_k(relevances: Sequence[float], scores: Sequence[float], *, k: int = 10) -> float:
    """Graded NDCG@k for a single query/user group."""
    if len(relevances) != len(scores) or not relevances:
        raise ValidationError("relevances and scores must be non-empty and equal length")
    kk = min(max(1, int(k)), len(relevances))
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:kk]
    ideal = sorted((float(r) for r in relevances), reverse=True)[:kk]
    dcg = sum(((2.0 ** float(relevances[i])) - 1.0) / math.log2(rank + 2) for rank, i in enumerate(order))
    idcg = sum(((2.0 ** r) - 1.0) / math.log2(rank + 2) for rank, r in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def average_precision_at_k(relevances: Sequence[float], scores: Sequence[float], *, k: int = 10) -> float:
    if len(relevances) != len(scores) or not relevances:
        raise ValidationError("relevances and scores must be non-empty and equal length")
    total_rel = sum(1 for r in relevances if float(r) > 0.0)
    if total_rel == 0:
        return 0.0
    kk = min(max(1, int(k)), len(relevances))
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:kk]
    hits = 0
    acc = 0.0
    for rank, i in enumerate(order, start=1):
        if float(relevances[i]) > 0.0:
            hits += 1
            acc += hits / rank
    return float(acc / min(total_rel, kk))


def reciprocal_rank(relevances: Sequence[float], scores: Sequence[float]) -> float:
    if len(relevances) != len(scores) or not relevances:
        raise ValidationError("relevances and scores must be non-empty and equal length")
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    for rank, i in enumerate(order, start=1):
        if float(relevances[i]) > 0.0:
            return float(1.0 / rank)
    return 0.0


def evaluate_query_groups(
    query_ids: Sequence[Any],
    relevances: Sequence[float],
    scores: Sequence[float],
    *,
    k: int = 10,
) -> dict[str, Any]:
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
    """Fast query-normalized L2 ridge regression ranking baseline."""

    def __init__(self, *, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.w_: Any = None

    def fit(self, X: Any, y: Sequence[float], query_ids: Sequence[Any]) -> "PointwiseRidgeRanker":
        import numpy as np

        Z = _query_standardize(X, query_ids)
        yv = np.asarray(y, dtype=np.float64)
        p = Z.shape[1]
        a = Z.T @ Z + self.l2 * np.eye(p, dtype=np.float64)
        b = Z.T @ yv
        self.w_ = np.linalg.solve(a, b)
        return self

    def predict(self, X: Any, query_ids: Sequence[Any]) -> Any:
        Z = _query_standardize(X, query_ids)
        return Z @ self.w_


class PairwiseLogisticRanker:
    """L2-regularized within-query pairwise logistic ranker (linear RankNet)."""

    def __init__(self, *, l2: float = 0.5, max_pairs_per_query: int = 200, seed: int = 42) -> None:
        self.l2 = float(l2)
        self.max_pairs_per_query = int(max_pairs_per_query)
        self.seed = int(seed)
        self.w_: Any = None

    def fit(self, X: Any, y: Sequence[float], query_ids: Sequence[Any]) -> "PairwiseLogisticRanker":
        import numpy as np
        from scipy.optimize import minimize

        Z = _query_standardize(X, query_ids)
        yv = np.asarray(y, dtype=np.float64)
        p = Z.shape[1]
        groups: dict[Any, list[int]] = {}
        for i, q in enumerate(query_ids):
            groups.setdefault(q, []).append(i)

        rng = np.random.default_rng(self.seed)
        diffs_list: list[Any] = []
        for idxs in groups.values():
            q_pairs: list[tuple[int, int]] = []
            for a in range(len(idxs)):
                ia = idxs[a]
                for b in range(len(idxs)):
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
            z = np.clip(D @ w, -30.0, 30.0)
            # log(1 + exp(-z)) stably
            loss = float(np.mean(np.logaddexp(0.0, -z))) + 0.5 * self.l2 * float(np.dot(w, w))
            sig_neg = 1.0 / (1.0 + np.exp(z))
            grad = -(D.T @ sig_neg) * inv_m + self.l2 * w
            return loss, grad

        res = minimize(loss_and_grad, np.zeros(p, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": 250})
        self.w_ = np.asarray(res.x, dtype=np.float64)
        return self

    def predict(self, X: Any, query_ids: Sequence[Any]) -> Any:
        Z = _query_standardize(X, query_ids)
        return Z @ self.w_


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
        vals = []
        for u, it, r in interactions:
            mat[self.user_idx_[u], self.item_idx_[it]] = float(r)
            vals.append(float(r))
        self.global_mean_ = float(np.mean(vals))
        centered = np.where(np.isfinite(mat), mat - self.global_mean_, 0.0)
        u_s, s_v, vt = np.linalg.svd(centered, full_matrices=False)
        k = max(1, min(self.rank, len(s_v)))
        self.pred_matrix_ = self.global_mean_ + (u_s[:, :k] * s_v[:k]) @ vt[:k, :]

        if item_features:
            self.item_features_ = {it: np.asarray(v, dtype=np.float64) for it, v in item_features.items()}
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "selected_model": self.selected_model,
            "cv_metrics": self.cv_metrics,
            "resource_report": self.resource_report,
            "report_artifact_sha256": self.report_artifact_sha256,
            "ledger_head_seq": self.ledger_head_seq,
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
        uniq_q = sorted(set(q_list), key=str)
        if len(uniq_q) < 2:
            raise ValidationError("Ranking CV requires >= 2 distinct query groups")
        rng = np.random.default_rng(seed)
        perm_q = [uniq_q[int(i)] for i in rng.permutation(len(uniq_q))]
        kf = max(2, min(int(n_splits), len(perm_q)))
        buckets = [set(perm_q[i::kf]) for i in range(kf)]

        oof_scores = {m: np.zeros(len(y_arr), dtype=np.float64) for m in ("pointwise_ridge", "pairwise_logistic")}
        for va_q in buckets:
            tr_i = [i for i, q in enumerate(q_list) if q not in va_q]
            va_i = [i for i, q in enumerate(q_list) if q in va_q]
            q_tr = [q_list[i] for i in tr_i]
            q_va = [q_list[i] for i in va_i]
            pr = PointwiseRidgeRanker(l2=1.0).fit(X_arr[tr_i], y_arr[tr_i], q_tr)
            pw = PairwiseLogisticRanker(l2=0.5, seed=seed).fit(X_arr[tr_i], y_arr[tr_i], q_tr)
            oof_scores["pointwise_ridge"][va_i] = pr.predict(X_arr[va_i], q_va)
            oof_scores["pairwise_logistic"][va_i] = pw.predict(X_arr[va_i], q_va)

        cv_metrics = {m: evaluate_query_groups(q_list, y_arr.tolist(), sc.tolist(), k=k) for m, sc in oof_scores.items()}
        ndcg_key = f"ndcg@{k}"
        selected = max(cv_metrics, key=lambda m: (cv_metrics[m][ndcg_key], cv_metrics[m][f"map@{k}"], m == "pairwise_logistic"))
        mem_rep = self.resources.verify_enforcement(require_hard_limit=False).to_dict()
        ds_sha = sha256_bytes(X_arr.tobytes() + y_arr.tobytes())

        registry = ArtifactRegistry(self.workspace_dir / "cas")
        with (
            WalEventLedger(self.workspace_dir / "ledger.sqlite3") as ledger,
            ExperimentStore(self.workspace_dir / "experiments.sqlite3") as store,
        ):
            store.register_dataset(DatasetSpec(dataset_id, "ranking-v1", (int(X_arr.shape[0]), int(X_arr.shape[1])), "float64", tuple(f"f{i}" for i in range(int(X_arr.shape[1]))), ds_sha))
            store.record_experiment(f"{run_id}:{selected}", dataset_id, selected, ndcg_key, cv_metrics[selected][ndcg_key], seed, {"n_queries": len(uniq_q)})
            rep_doc = {"run_id": run_id, "created_at": utc_now_iso(), "dataset_sha256": ds_sha, "selected_model": selected, "cv_metrics": cv_metrics, "resource_report": mem_rep}
            rep_sha = registry.put_bytes(strict_json_dumps(rep_doc).encode("utf-8"))
            ledger.append(f"{run_id}:done", "RANKING_DISCOVERY_COMPLETED", {"report_sha256": rep_sha, "selected_model": selected}, actor="amde_v8.ranking")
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
        )


__all__ = [
    "HybridRecommender",
    "PairwiseLogisticRanker",
    "PointwiseRidgeRanker",
    "RankingDiscoveryWorkflow",
    "RankingRunReport",
    "average_precision_at_k",
    "evaluate_query_groups",
    "ndcg_at_k",
    "reciprocal_rank",
]
