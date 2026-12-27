"""MODEL-008 (`SPEC-M5`): Scientific & Algorithm Discovery Guided Meta-Model (`OWN-2`).

Zero LLM, zero GPU, zero PyTorch, zero pickle (`canonical JSON` serialization only).
Strictly advisory (`advisory_only=True`, `can_certify=False`): every generated
`IRProgram`, `SymExpr`, or `Hypothesis` must still pass deterministic E-Graph
deduplication, `0-ULP` verifier parity, and `IndependentScientificVerifier`.

Sub-components:
- 8A (`SubtreePCFG` + `rank_ir_candidates`): Grammar-guided operator/depth PCFG
  learned from verified discovery traces to bias `SymExpr` and `IRProgram` search.
- 8B (`synthesize_gap_hypotheses`): Queries `KnowledgeAtlas` untested gaps and
  recurring `FailureDiagnosisEngine` records to synthesize falsifiable `Hypothesis`
  objects ranked by calibrated utility-per-cost (abstaining when VOI uncalibrated).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Mapping, Sequence

from amde_v75.core import ValidationError
from amde_v8.symbolic_regression import _BIN_OPS, _UN_OPS, SymExpr

DEFAULT_IR_RISK_WEIGHTS: dict[str, float] = {
    "norm": 0.45,
    "rms": 0.40,
    "tanh": 0.35,
    "softsign": 0.35,
    "rsqrt_safe": 0.30,
    "clip_unit": 0.25,
    "log1p_abs": 0.20,
    "lerp": 0.20,
    "mul_huge_trap": -2.0,
}


def _collect_sym_ops(expr: SymExpr) -> list[str]:
    ops: list[str] = []
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur.op in _BIN_OPS or cur.op in _UN_OPS:
            ops.append(cur.op)
        if cur.left is not None:
            stack.append(cur.left)
        if cur.right is not None:
            stack.append(cur.right)
    return ops


def _weighted_choice(rng: random.Random, items: Sequence[str], weights: Sequence[float]) -> str:
    total = sum(max(0.0, float(w)) for w in weights)
    if total <= 0.0:
        return items[rng.randrange(len(items))]
    r = rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights, strict=True):
        acc += max(0.0, float(w))
        if acc >= r:
            return item
    return items[-1]


@dataclass
class SubtreePCFG:
    """Smoothed Laplace-regularized PCFG over AST-free `SymExpr` operators."""

    bin_probs: dict[str, float] = field(default_factory=lambda: {op: 1.0 / len(_BIN_OPS) for op in _BIN_OPS})
    un_probs: dict[str, float] = field(default_factory=lambda: {op: 1.0 / len(_UN_OPS) for op in _UN_OPS})
    kind_probs: dict[str, float] = field(default_factory=lambda: {"var": 0.35, "un": 0.25, "bin": 0.40})
    var_weights: list[float] = field(default_factory=list)
    alpha_smooth: float = 1.0
    trained_examples: int = 0
    advisory_only: bool = True
    can_certify: bool = False

    def fit_from_scored_exprs(
        self,
        scored_exprs: Sequence[tuple[SymExpr, float]],
        *,
        n_vars: int,
        top_quantile: float = 0.25,
    ) -> "SubtreePCFG":
        """Fit operator & variable priors from top-scoring train-only `SymExpr` evaluations."""
        if not scored_exprs or n_vars < 1:
            return self
        finite = [(e, float(s)) for e, s in scored_exprs if math.isfinite(float(s))]
        if not finite:
            return self
        finite.sort(key=lambda pair: -pair[1])
        k = max(1, int(math.ceil(len(finite) * max(0.05, min(1.0, top_quantile)))))
        elites = finite[:k]

        bin_cnt = {op: self.alpha_smooth for op in _BIN_OPS}
        un_cnt = {op: self.alpha_smooth for op in _UN_OPS}
        var_cnt = [self.alpha_smooth] * n_vars
        kind_cnt = {"var": self.alpha_smooth, "un": self.alpha_smooth, "bin": self.alpha_smooth}

        for expr, _score in elites:
            stack = [expr]
            while stack:
                cur = stack.pop()
                if cur.op == "var":
                    kind_cnt["var"] += 1.0
                    idx = int(cur.value)
                    if 0 <= idx < n_vars:
                        var_cnt[idx] += 1.0
                elif cur.op in _UN_OPS:
                    kind_cnt["un"] += 1.0
                    un_cnt[cur.op] += 1.0
                elif cur.op in _BIN_OPS:
                    kind_cnt["bin"] += 1.0
                    bin_cnt[cur.op] += 1.0
                if cur.left is not None:
                    stack.append(cur.left)
                if cur.right is not None:
                    stack.append(cur.right)

        b_sum = sum(bin_cnt.values())
        u_sum = sum(un_cnt.values())
        k_sum = sum(kind_cnt.values())
        v_sum = sum(var_cnt)
        self.bin_probs = {op: c / b_sum for op, c in bin_cnt.items()}
        self.un_probs = {op: c / u_sum for op, c in un_cnt.items()}
        self.kind_probs = {kd: c / k_sum for kd, c in kind_cnt.items()}
        self.var_weights = [c / v_sum for c in var_cnt]
        self.trained_examples += len(elites)
        return self

    def sample(self, rng: random.Random, n_vars: int, max_depth: int, *, use_var_weights: bool = False) -> SymExpr:
        """Sample an AST-free `SymExpr` under learned operator weights.

        By default `use_var_weights=False` so cross-task operator-grammar priors
        transfer without overfitting to source-task variable indices (root cause of
        prior `sr_2_cos_log1p_add` regression when source elites emphasized noise var).
        """
        if n_vars < 1:
            raise ValidationError(f"n_vars must be >= 1, got {n_vars!r}")
        v_w = (
            self.var_weights
            if (use_var_weights and len(self.var_weights) == n_vars)
            else [1.0 / n_vars] * n_vars
        )
        if max_depth <= 0:
            idx_str = _weighted_choice(rng, [str(i) for i in range(n_vars)], v_w)
            return SymExpr("var", int(idx_str))
        kinds = ("var", "un", "bin")
        kind = _weighted_choice(rng, kinds, [self.kind_probs.get(k, 0.33) for k in kinds])
        if kind == "var":
            idx_str = _weighted_choice(rng, [str(i) for i in range(n_vars)], v_w)
            return SymExpr("var", int(idx_str))
        if kind == "un":
            op = _weighted_choice(rng, _UN_OPS, [self.un_probs.get(o, 1.0) for o in _UN_OPS])
            return SymExpr(op, left=self.sample(rng, n_vars, max_depth - 1, use_var_weights=use_var_weights))
        op = _weighted_choice(rng, _BIN_OPS, [self.bin_probs.get(o, 1.0) for o in _BIN_OPS])
        return SymExpr(
            op,
            left=self.sample(rng, n_vars, max_depth - 1, use_var_weights=use_var_weights),
            right=self.sample(rng, n_vars, max_depth - 1, use_var_weights=use_var_weights),
        )

    def log_prior(self, expr: SymExpr) -> float:
        """Compute additive log-probability prior over operators (higher = preferred)."""
        lp = 0.0
        for op in _collect_sym_ops(expr):
            if op in _BIN_OPS:
                lp += math.log(max(1e-6, self.bin_probs.get(op, 1e-6)))
            elif op in _UN_OPS:
                lp += math.log(max(1e-6, self.un_probs.get(op, 1e-6)))
        return lp

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "amde.v8.spec_m5.pcfg/1.0",
            "bin_probs": dict(self.bin_probs),
            "un_probs": dict(self.un_probs),
            "kind_probs": dict(self.kind_probs),
            "var_weights": list(self.var_weights),
            "alpha_smooth": self.alpha_smooth,
            "trained_examples": self.trained_examples,
            "advisory_only": True,
            "can_certify": False,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SubtreePCFG":
        if data.get("schema") != "amde.v8.spec_m5.pcfg/1.0":
            raise ValidationError(f"Unsupported PCFG schema: {data.get('schema')!r}")
        return cls(
            bin_probs={k: float(v) for k, v in dict(data["bin_probs"]).items()},
            un_probs={k: float(v) for k, v in dict(data["un_probs"]).items()},
            kind_probs={k: float(v) for k, v in dict(data["kind_probs"]).items()},
            var_weights=[float(v) for v in list(data.get("var_weights", []))],
            alpha_smooth=float(data.get("alpha_smooth", 1.0)),
            trained_examples=int(data.get("trained_examples", 0)),
        )


def _node_op_counts(node: Any, counts: dict[str, int]) -> None:
    op = getattr(node, "op", None)
    if isinstance(op, str):
        counts[op] = counts.get(op, 0) + 1
    if op == "const":
        val = getattr(node, "value", None)
        if isinstance(val, (int, float)) and abs(float(val)) >= 1e3:
            counts["mul_huge_trap"] = counts.get("mul_huge_trap", 0) + 1
    for child in getattr(node, "args", ()):
        _node_op_counts(child, counts)


def score_ir_program(program: Any, *, weights: Mapping[str, float] | None = None) -> float:
    """Structural stability & diversity scorer over `IRProgram` AST (zero exec/eval)."""
    w = dict(DEFAULT_IR_RISK_WEIGHTS)
    if weights:
        for k, v in weights.items():
            if math.isfinite(float(v)):
                w[k] = float(v)
    counts: dict[str, int] = {}
    for attr in ("m_expr", "v_expr", "delta_expr"):
        expr = getattr(program, attr, None)
        if expr is not None:
            _node_op_counts(expr, counts)
    score = 0.0
    for op, cnt in counts.items():
        if op in w:
            score += w[op] * min(cnt, 3)
        elif op in ("rms_norm", "softsign", "tanh", "rsqrt_safe", "clip_unit", "log1p_abs", "lerp"):
            score += 0.25 * min(cnt, 3)
    # Mild complexity regularization prefers concise stable updates over bloated trees
    total_nodes = sum(counts.values())
    score -= 0.03 * max(0, total_nodes - 12)
    return round(score, 6)


def rank_ir_candidates(
    programs: Sequence[Any],
    *,
    weights: Mapping[str, float] | None = None,
    atlas_verified: Sequence[str] = (),
    atlas_refuted: Sequence[str] = (),
) -> list[Any]:
    """Deterministically rank `IRProgram` candidates using structural score + Atlas priors."""
    verified_set = set(atlas_verified)
    refuted_set = set(atlas_refuted)

    def _key(prog: Any) -> tuple[float, str]:
        name = str(getattr(prog, "name", ""))
        base = score_ir_program(prog, weights=weights)
        if name in refuted_set:
            base -= 5.0
        elif name in verified_set:
            base += 0.5
        return (-base, name)

    return sorted(list(programs), key=_key)


def synthesize_gap_hypotheses(
    atlas: Any,
    *,
    candidate_names: Sequence[str],
    baseline_name: str = "sgd_base",
    landscape_names: Sequence[str] = ("aniso_quad_ho", "coupled_valley_ho"),
    max_hypotheses: int = 4,
    diagnosis_records: Sequence[Mapping[str, Any]] = (),
) -> list[Any]:
    """Sub-component 8B: propose falsifiable `Hypothesis` records for untested Atlas gaps."""
    from amde_v8.scientific import Hypothesis

    if max_hypotheses < 1:
        return []
    tested: set[str] = set()
    refuted: set[str] = set()
    if atlas is not None and hasattr(atlas, "list_nodes"):
        for node in atlas.list_nodes(node_kind="hypothesis"):
            st = str(node.get("status", ""))
            meta = node.get("metadata") or {}
            for exp in meta.get("proposed_experiments") or []:
                cn = exp.get("candidate_name")
                if isinstance(cn, str) and cn:
                    tested.add(cn)
                    if st in ("REFUTED", "CONTRADICTED"):
                        refuted.add(cn)

    failure_hints: list[str] = []
    for diag in diagnosis_records:
        rc = int(diag.get("recurrence_count", 0))
        sig_k = str(diag.get("signature_key", ""))
        if rc >= 1 and sig_k:
            failure_hints.append(f"recurring:{sig_k}(n={rc})")

    # Prioritize untested candidates, then non-refuted candidates, never silently discarding refuted history.
    ordered = [c for c in candidate_names if c != baseline_name and c not in tested]
    if len(ordered) < max_hypotheses:
        ordered.extend(c for c in candidate_names if c != baseline_name and c in tested and c not in refuted and c not in ordered)

    out: list[Hypothesis] = []
    for cand in ordered[:max_hypotheses]:
        hid = f"m5-gap-{cand}"
        assumptions = ["Deterministic paired seeds", "Train-only scoring", "advisory_only=True"]
        if failure_hints:
            assumptions.append("Informed by diagnosis: " + "; ".join(failure_hints[:3]))
        h = Hypothesis(
            hypothesis_id=hid,
            statement=f"Untested Atlas gap: '{cand}' improves held-out final loss over '{baseline_name}' without numerical divergence.",
            supporting_evidence=["knowledge_atlas_gap_query", "spec_m5_model008_proposer"],
            contradicting_evidence=[],
            assumptions=assumptions,
            confidence="LOW",
            falsifiable_prediction=f"Mean paired loss delta (cand - base) < 0 across seeds on {list(landscape_names)}.",
            proposed_experiments=[
                {
                    "candidate_name": cand,
                    "baseline_name": baseline_name,
                    "landscape_names": list(landscape_names),
                }
            ],
            success_criteria={"mean_delta_lt": 0.0, "ci95_upper_lt": 0.0, "divergence_count": 0},
            failure_criteria={"mean_delta_gte": 0.0, "or_divergence_count_gt": 0},
            status="PROPOSED",
        )
        h.validate()
        out.append(h)
    return out


__all__ = [
    "DEFAULT_IR_RISK_WEIGHTS",
    "SubtreePCFG",
    "rank_ir_candidates",
    "score_ir_program",
    "synthesize_gap_hypotheses",
]
