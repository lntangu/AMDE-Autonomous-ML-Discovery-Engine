"""Track 7.2: Semantic & Behavioral Fingerprinting with LSH Index and Collision Audit.

Goes beyond syntax hashing by indexing continuous multi-trajectory behavioral
signatures (trajectory norms, sign dominance, scale adaptivity, memory persistence,
scale/horizon/aniso stability, plus algebraic operator distribution) via deterministic
random-hyperplane LSH + exact cosine similarity verification.

Conservative by design: only treats two candidates as semantic duplicates if BOTH
cosine similarity >= `cosine_threshold` AND descriptor L_inf distance <= `max_desc_diff`,
preventing false elimination of genuinely distinct optimizers.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from amde.v6.qd_archive import BehavioralProbe


def build_semantic_embedding(probe_result: dict[str, Any], features: Sequence[float]) -> np.ndarray:
    """Construct L2-normalized behavioral-structural embedding for similarity indexing."""
    desc = np.asarray(probe_result.get("descriptor", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    stabs = np.array(
        [
            float(probe_result.get("scale_stability", 1.0)),
            float(probe_result.get("horizon_stability", 1.0)),
            float(probe_result.get("aniso_equalization", 0.5)),
        ],
        dtype=np.float64,
    )
    feats = np.asarray(features, dtype=np.float64)
    op_tail = feats[10:18] if feats.size >= 18 else np.zeros(8, dtype=np.float64)
    raw = np.concatenate([desc * 2.0, stabs * 1.5, op_tail])
    norm = float(np.linalg.norm(raw))
    if norm > 1e-12:
        return raw / norm
    return raw


class BehavioralFingerprintIndex:
    """Fast LSH + cosine-verified approximate semantic deduplication index."""

    def __init__(
        self,
        *,
        cosine_threshold: float = 0.997,
        max_desc_diff: float = 0.04,
        n_tables: int = 4,
        n_bits: int = 8,
        seed: int = 2026,
    ) -> None:
        self.cosine_threshold = float(cosine_threshold)
        self.max_desc_diff = float(max_desc_diff)
        self.n_tables = int(n_tables)
        self.n_bits = int(n_bits)
        self.dim = 15  # 4 desc + 3 stabilities + 8 op family frequencies
        rng = np.random.RandomState(seed)
        self._planes = [rng.randn(self.n_bits, self.dim) for _ in range(self.n_tables)]
        self._buckets: list[dict[int, list[int]]] = [{} for _ in range(self.n_tables)]
        self._vectors: list[np.ndarray] = []
        self._descriptors: list[np.ndarray] = []
        self._keys: list[str] = []
        self.approx_dups_detected: int = 0
        self.bucket_lookups: int = 0

    def _hash_vec(self, vec: np.ndarray, table_idx: int) -> int:
        proj = self._planes[table_idx] @ vec
        bits = 0
        for b, val in enumerate(proj):
            if val >= 0.0:
                bits |= 1 << b
        return bits

    def is_near_duplicate(
        self,
        probe_result: dict[str, Any],
        features: Sequence[float],
        *,
        record_if_novel: bool = True,
        key: str = "",
    ) -> tuple[bool, float, str | None]:
        vec = build_semantic_embedding(probe_result, features)
        desc = np.asarray(probe_result.get("descriptor", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        self.bucket_lookups += 1

        candidate_ids: set[int] = set()
        for t in range(self.n_tables):
            h = self._hash_vec(vec, t)
            for idx in self._buckets[t].get(h, ()):
                candidate_ids.add(idx)

        best_sim = -1.0
        best_match: str | None = None
        for idx in candidate_ids:
            sim = float(np.dot(vec, self._vectors[idx]))
            if sim > best_sim:
                best_sim = sim
                best_match = self._keys[idx]
            if sim >= self.cosine_threshold:
                desc_diff = float(np.max(np.abs(desc - self._descriptors[idx])))
                if desc_diff <= self.max_desc_diff:
                    self.approx_dups_detected += 1
                    return True, sim, self._keys[idx]

        if record_if_novel:
            new_id = len(self._vectors)
            self._vectors.append(vec)
            self._descriptors.append(desc)
            self._keys.append(key or f"fp_{new_id}")
            for t in range(self.n_tables):
                h = self._hash_vec(vec, t)
                self._buckets[t].setdefault(h, []).append(new_id)

        return False, max(0.0, best_sim), best_match


def audit_fingerprint_fidelity(
    *,
    cosine_threshold: float = 0.997,
    max_desc_diff: float = 0.04,
) -> dict[str, Any]:
    """Empirically measure FP rate (distinct optimizers flagged duplicate) & FN rate (equivalent rewrites missed)."""
    from amde.v6.ir import (
        MAX_DEPTH,
        MAX_NODES_PER_EXPR,
        MAX_TOTAL_NODES,
        AlgIRProgram,
        make_baseline_programs,
        make_op_node,
    )
    from amde.v7.discovery import extract_behavioral_features
    from amde.v7.native import native_behavioral_probe, native_egraph_canonicalize

    probe = BehavioralProbe(dim=8)
    baselines = make_baseline_programs()
    index = BehavioralFingerprintIndex(cosine_threshold=cosine_threshold, max_desc_diff=max_desc_diff)

    false_positives = 0
    distinct_pairs_checked = 0
    base_records: dict[str, tuple[dict[str, Any], np.ndarray]] = {}

    # 1. Insert genuinely distinct baselines; measure false-positive collision rate
    for name, prog in baselines.items():
        pr = native_behavioral_probe(prog, probe, check_scale_invariance=True)
        if not pr.get("valid", False):
            continue
        feats = extract_behavioral_features(prog, pr)
        base_records[name] = (pr, feats)
        if index._vectors:
            distinct_pairs_checked += 1
        is_dup, _, _ = index.is_near_duplicate(pr, feats, record_if_novel=True, key=name)
        if is_dup:
            false_positives += 1

    # 2. Construct exact float64-preserving wrappers on each baseline. `x + 0`
    # can change signed zero, so use double negation and multiplication by +1.
    false_negatives = 0
    equiv_checked = 0
    equiv_skipped_for_limits = 0
    for name, prog in baselines.items():
        if name not in base_records:
            continue
        expressions = {
            "m_expr": prog.m_expr,
            "v_expr": prog.v_expr,
            "delta_expr": prog.delta_expr,
        }
        target_name, target_expr = min(expressions.items(), key=lambda item: item[1].depth())
        total_nodes = prog.m_expr.node_count() + prog.v_expr.node_count() + prog.delta_expr.node_count()
        if (
            target_expr.depth() + 2 > MAX_DEPTH
            or target_expr.node_count() + 2 > MAX_NODES_PER_EXPR
            or total_nodes + 2 > MAX_TOTAL_NODES
        ):
            equiv_skipped_for_limits += 1
            continue
        expressions[target_name] = make_op_node(
            "neg", [make_op_node("neg", [target_expr])]
        )
        rewritten = AlgIRProgram(**expressions, name=f"{name}_equiv")
        canon, _ = native_egraph_canonicalize(rewritten)
        pr_eq = native_behavioral_probe(canon, probe, check_scale_invariance=True)
        if not pr_eq.get("valid", False):
            continue
        feats_eq = extract_behavioral_features(canon, pr_eq)
        equiv_checked += 1
        is_dup, _, _ = index.is_near_duplicate(pr_eq, feats_eq, record_if_novel=False, key=f"{name}_equiv")
        if not is_dup:
            false_negatives += 1

    fp_rate = false_positives / max(1, distinct_pairs_checked)
    fn_rate = false_negatives / max(1, equiv_checked)
    return {
        "cosine_threshold": cosine_threshold,
        "max_desc_diff": max_desc_diff,
        "distinct_baselines_indexed": len(base_records),
        "distinct_checks": distinct_pairs_checked,
        "false_positives": false_positives,
        "false_positive_rate": round(fp_rate, 6),
        "equivalent_rewrites_checked": equiv_checked,
        "equivalent_rewrites_skipped_for_ir_limits": equiv_skipped_for_limits,
        "false_negatives": false_negatives,
        "false_negative_rate": round(fn_rate, 6),
    }
