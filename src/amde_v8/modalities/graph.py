"""Phase AI.6: Graph Modality Pipeline (PageRank, clustering coef, link prediction, label propagation, communities, anomalies)."""

from __future__ import annotations

from collections import Counter, deque
import math
from typing import Any, Sequence

from amde_v75.core import ValidationError
from amde_v8.modalities import ModalityResult, accuracy, macro_f1


class SimpleGraph:
    def __init__(self, num_nodes: int, edges: Sequence[tuple[int, int]], *, directed: bool = False) -> None:
        if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 1:
            raise ValidationError("num_nodes must be an integer >= 1")
        self.num_nodes = num_nodes
        self.directed = directed
        self.adj: list[set[int]] = [set() for _ in range(num_nodes)]
        for u, v in edges:
            if not (0 <= u < num_nodes and 0 <= v < num_nodes):
                raise ValidationError(f"Edge ({u}, {v}) out of bounds for num_nodes={num_nodes}")
            if u == v:
                continue
            self.adj[u].add(v)
            if not directed:
                self.adj[v].add(u)

    def connected_components(self) -> list[list[int]]:
        seen = [False] * self.num_nodes
        comps: list[list[int]] = []
        for s in range(self.num_nodes):
            if seen[s]:
                continue
            comp: list[int] = []
            q = deque([s])
            seen[s] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for v in self.adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        q.append(v)
            comps.append(sorted(comp))
        return comps

    def pagerank(self, *, damping: float = 0.85, iters: int = 30) -> list[float]:
        if isinstance(damping, bool) or not math.isfinite(float(damping)) or not (0.0 < float(damping) < 1.0):
            raise ValidationError("damping must be finite and in (0, 1)")
        if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
            raise ValidationError("iters must be an integer >= 1")
        n = self.num_nodes
        pr = [1.0 / n] * n
        for _ in range(iters):
            nxt = [(1.0 - damping) / n] * n
            dangling = sum(pr[u] for u in range(n) if not self.adj[u])
            share_d = damping * dangling / n
            for u in range(n):
                nxt[u] += share_d
                deg = len(self.adj[u])
                if deg > 0:
                    w = damping * pr[u] / deg
                    for v in self.adj[u]:
                        nxt[v] += w
            pr = nxt
        return pr

    def clustering_coefficients(self) -> list[float]:
        coeffs: list[float] = []
        for u in range(self.num_nodes):
            nbrs = list(self.adj[u])
            k = len(nbrs)
            if k < 2:
                coeffs.append(0.0)
                continue
            links = 0
            for i in range(k):
                for j in range(i + 1, k):
                    if nbrs[j] in self.adj[nbrs[i]]:
                        links += 1
            coeffs.append((2.0 * links) / (k * (k - 1)))
        return coeffs

    def detect_communities_label_prop(self, *, max_iters: int = 20) -> list[int]:
        labels = list(range(self.num_nodes))
        for _ in range(max_iters):
            changed = False
            for u in range(self.num_nodes):
                if not self.adj[u]:
                    continue
                cnt = Counter(labels[v] for v in self.adj[u])
                best_lbl = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                if best_lbl != labels[u]:
                    labels[u] = best_lbl
                    changed = True
            if not changed:
                break
        return labels

    def node_classification_label_prop(
        self,
        seed_labels: dict[int, Any],
        test_nodes: Sequence[int],
        test_labels: Sequence[Any] | None = None,
        *,
        max_iters: int = 25,
    ) -> ModalityResult:
        labels: dict[int, Any] = dict(seed_labels)
        for _ in range(max_iters):
            changed = False
            for u in range(self.num_nodes):
                if u in seed_labels:
                    continue
                nbr_lbls = [labels[v] for v in self.adj[u] if v in labels]
                if not nbr_lbls:
                    continue
                cnt = Counter(nbr_lbls)
                best = sorted(cnt.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
                if labels.get(u) != best:
                    labels[u] = best
                    changed = True
            if not changed:
                break
        fallback = sorted(seed_labels.values(), key=str)[0] if seed_labels else 0
        preds = [labels.get(u, fallback) for u in test_nodes]
        metrics: dict[str, Any] = {"n_nodes": self.num_nodes, "n_test": len(test_nodes)}
        if test_labels is not None:
            metrics["accuracy"] = round(accuracy(test_labels, preds), 6)
            metrics["f1_macro"] = round(macro_f1(test_labels, preds), 6)
        return ModalityResult("graph", "node_classification", "amde.v8.graph_label_prop", metrics, preds, 3)

    def predict_links_adamic_adar(self, candidate_pairs: Sequence[tuple[int, int]]) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for u, v in candidate_pairs:
            if not (0 <= u < self.num_nodes and 0 <= v < self.num_nodes):
                raise ValidationError(f"Candidate pair ({u}, {v}) out of bounds for num_nodes={self.num_nodes}")
            common = self.adj[u] & self.adj[v]
            score = sum(1.0 / math.log(max(2, len(self.adj[w]))) for w in common)
            scored.append({"u": u, "v": v, "score": round(score, 6), "common_neighbors": len(common)})
        scored.sort(key=lambda r: (-r["score"], r["u"], r["v"]))
        return scored

    def structural_anomaly_scores(self) -> ModalityResult:
        degs = [float(len(self.adj[u])) for u in range(self.num_nodes)]
        prs = self.pagerank()
        ccs = self.clustering_coefficients()
        mu_d = sum(degs) / self.num_nodes
        sd_d = math.sqrt(sum((d - mu_d) ** 2 for d in degs) / self.num_nodes) + 1e-12
        mu_p = sum(prs) / self.num_nodes
        sd_p = math.sqrt(sum((p - mu_p) ** 2 for p in prs) / self.num_nodes) + 1e-12
        scores = [
            round(0.5 * abs(degs[u] - mu_d) / sd_d + 0.5 * abs(prs[u] - mu_p) / sd_p, 6)
            for u in range(self.num_nodes)
        ]
        return ModalityResult(
            "graph",
            "anomaly_detection",
            "amde.v8.graph_structural_zscore",
            {"mean_clustering": round(sum(ccs) / self.num_nodes, 6), "components": len(self.connected_components())},
            scores,
            3,
        )

    def to_normalized_csr(self, *, add_self_loops: bool = True) -> tuple[list[int], list[int], list[float]]:
        """Build symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} in CSR format."""
        n = self.num_nodes
        nbrs_list: list[list[int]] = []
        deg = [0.0] * n
        for u in range(n):
            s = set(self.adj[u])
            if add_self_loops:
                s.add(u)
            row = sorted(s)
            nbrs_list.append(row)
            deg[u] = float(len(row))
        inv_sqrt = [1.0 / math.sqrt(d) if d > 0.0 else 0.0 for d in deg]
        indptr = [0]
        indices: list[int] = []
        data: list[float] = []
        for u in range(n):
            du = inv_sqrt[u]
            for v in nbrs_list[u]:
                indices.append(v)
                data.append(du * inv_sqrt[v])
            indptr.append(len(indices))
        return indptr, indices, data

    def sign_diffusion_features(
        self,
        node_features: Sequence[Sequence[float]],
        *,
        hops: int = 2,
        add_self_loops: bool = True,
    ) -> dict[str, Any]:
        """SIGN-style multi-hop sparse diffusion using AMDE native CSR SpMM (CPU-first)."""
        from amde_v8.native_kernels import backend_used, sparse_csr_spmm_f64

        if isinstance(hops, bool) or not isinstance(hops, int) or hops < 0 or hops > 8:
            raise ValidationError(f"hops must be an integer in [0, 8], got {hops!r}")
        if len(node_features) != self.num_nodes:
            raise ValidationError(f"Expected {self.num_nodes} node feature rows, got {len(node_features)}")
        dim = len(node_features[0]) if node_features else 0
        if dim == 0:
            raise ValidationError("node_features must have >= 1 column")
        h0: list[list[float]] = []
        for row in node_features:
            if len(row) != dim:
                raise ValidationError("Inconsistent node feature row dimension")
            vals = [float(v) for v in row]
            if any(not math.isfinite(v) for v in vals):
                raise ValidationError("node_features must be finite")
            h0.append(vals)

        indptr, indices, data = self.to_normalized_csr(add_self_loops=add_self_loops)
        blocks: list[list[list[float]]] = [h0]
        cur = h0
        for _ in range(hops):
            cur = sparse_csr_spmm_f64(self.num_nodes, indptr, indices, data, cur)
            blocks.append(cur)
        concat: list[list[float]] = []
        for i in range(self.num_nodes):
            r: list[float] = []
            for blk in blocks:
                r.extend(blk[i])
            concat.append(r)
        return {
            "features": concat,
            "n_nodes": self.num_nodes,
            "input_dim": dim,
            "hops": hops,
            "output_dim": dim * (hops + 1),
            "spmm_backend": backend_used(),
        }


__all__ = ["SimpleGraph"]
