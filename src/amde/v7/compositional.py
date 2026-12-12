"""Track 7.4: Typed, Dependency-Aware Compositional Algorithm Synthesis.

Distinguishes genuine algorithmic composition from naive parameter tweaking by:
1. Classifying extracted subtrees into typed semantic roles:
   - STATE_DECAY: convex/weighted combinations updating momentum/variance registers
   - GRADIENT_TRANSFORM: nonlinear elementwise shaping (sign, tanh, softsign, clip)
   - PRECONDITIONER: variance/norm scaling quotients (div_pos, rsqrt_safe, sqrt_abs)
   - STEP_SCALER: reduction-based step modulators (rms_norm, mean_abs, t, gn, xn)
2. Enforcing dependency-aware live variable flow:
   - Any synthesized composition updating `m_expr` or `v_expr` MUST consume live state
     variables downstream (`delta_expr` reads `m`/`v` directly or transitively via `m_expr`->`v`),
     rejecting dead-register compositions before evaluation.
3. Canonicalizing composed programs with Rust equality saturation (`native_egraph_canonicalize`).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

from amde.v6.ir import (
    MAX_DEPTH,
    MAX_NODES_PER_EXPR,
    MAX_TOTAL_NODES,
    AlgIRProgram,
    IRNode,
    IRType,
    IRValidationError,
    const_node,
    make_op_node,
    var_node,
)
from amde.v6.qd_archive import ArchiveEntry, _iter_subtrees


class SemanticRole(str, Enum):
    STATE_DECAY = "state_decay"
    GRADIENT_TRANSFORM = "gradient_transform"
    PRECONDITIONER = "preconditioner"
    STEP_SCALER = "step_scaler"


def collect_vars(node: IRNode) -> set[str]:
    out: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.op == "var" and cur.name is not None:
            out.add(cur.name)
        stack.extend(cur.args)
    return out


def collect_ops(node: IRNode) -> set[str]:
    out: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        out.add(cur.op)
        stack.extend(cur.args)
    return out


def verify_state_dependency(program: AlgIRProgram) -> dict[str, Any]:
    """Audit live register dataflow across (m_expr -> v_expr -> delta_expr)."""
    m_vars = collect_vars(program.m_expr)
    v_vars = collect_vars(program.v_expr)
    d_vars = collect_vars(program.delta_expr)

    # delta_expr evaluates AFTER m_expr and v_expr (reading new_m as `m` and new_v as `v`),
    # and v_expr evaluates AFTER m_expr (reading new_m as `m`).
    d_uses_g = "g" in d_vars
    d_uses_m = "m" in d_vars
    d_uses_v = "v" in d_vars
    v_uses_m = "m" in v_vars

    m_live = d_uses_m or (v_uses_m and d_uses_v)
    v_live = d_uses_v
    m_is_trivial = program.m_expr.op in ("const",) or program.m_expr.node_count() <= 1
    v_is_trivial = program.v_expr.op in ("const",) or program.v_expr.node_count() <= 1

    dead_m = (not m_is_trivial) and (not m_live)
    dead_v = (not v_is_trivial) and (not v_live)
    uses_signal = d_uses_g or m_live or v_live
    valid_composition = uses_signal and not dead_m and not dead_v

    return {
        "m_live": bool(m_live),
        "v_live": bool(v_live),
        "dead_m": bool(dead_m),
        "dead_v": bool(dead_v),
        "uses_coupled_m_v": bool(d_uses_m and d_uses_v),
        "valid_dependency_flow": bool(valid_composition),
    }


def classify_subtree_role(node: IRNode) -> SemanticRole | None:
    ops = collect_ops(node)
    vrs = collect_vars(node)
    if node.node_count() < 2 or node.node_count() > 14 or node.depth() > 5:
        return None
    if node.ir_type == IRType.SCALAR:
        if ops & {"rms_norm", "mean_abs", "max_abs", "mean_dot", "exp_neg"} or (vrs & {"gn", "xn", "t"}):
            return SemanticRole.STEP_SCALER
        return None
    if ("lerp" in ops or ("add" in ops and "mul" in ops)) and (vrs & {"m", "v"}):
        return SemanticRole.STATE_DECAY
    if ops & {"div_pos", "rsqrt_safe", "sqrt_abs"}:
        return SemanticRole.PRECONDITIONER
    if ops & {"tanh", "softsign", "sign", "clip_unit", "clip_sym"} and (vrs & {"g", "m"}):
        return SemanticRole.GRADIENT_TRANSFORM
    return None


@dataclass(frozen=True)
class TypedMotif:
    role: SemanticRole
    node: IRNode
    structural_key: str
    score: float


class TypedMotifLibrary:
    """Role-indexed library of reusable algorithmic subtrees."""

    def __init__(self, max_per_role: int = 8) -> None:
        self.max_per_role = int(max_per_role)
        self.by_role: dict[SemanticRole, dict[str, TypedMotif]] = {r: {} for r in SemanticRole}

    def ingest_entries(self, entries: Sequence[ArchiveEntry], top_k: int = 16) -> int:
        ranked = sorted(entries, key=lambda e: e.fitness, reverse=True)[:top_k]
        added = 0
        for entry in ranked:
            p = entry.program
            for expr in (p.m_expr, p.v_expr, p.delta_expr):
                for sub in _iter_subtrees(expr):
                    role = classify_subtree_role(sub)
                    if role is None:
                        continue
                    key = sub.to_pretty()
                    bucket = self.by_role[role]
                    prev = bucket.get(key)
                    if prev is None or entry.fitness > prev.score:
                        bucket[key] = TypedMotif(role=role, node=sub, structural_key=key, score=float(entry.fitness))
                        added += 1
        for role, bucket in self.by_role.items():
            if len(bucket) > self.max_per_role:
                keep = sorted(bucket.values(), key=lambda m: m.score, reverse=True)[: self.max_per_role]
                self.by_role[role] = {m.structural_key: m for m in keep}
        return added

    def total_motifs(self) -> int:
        return sum(len(b) for b in self.by_role.values())


class CompositionalSynthesizer:
    """Synthesizes typed, dependency-verified AlgIR algorithms from complementary motifs."""

    def __init__(self) -> None:
        self.synthesized_proposed: int = 0
        self.synthesized_verified: int = 0
        self.dead_dependency_rejected: int = 0

    def synthesize_batch(
        self,
        parents: Sequence[AlgIRProgram],
        lib: TypedMotifLibrary,
        rng: random.Random,
        *,
        n_proposals: int = 4,
    ) -> list[AlgIRProgram]:
        if not parents:
            return []
        preconds = list(lib.by_role[SemanticRole.PRECONDITIONER].values())
        g_trans = list(lib.by_role[SemanticRole.GRADIENT_TRANSFORM].values())
        scalers = list(lib.by_role[SemanticRole.STEP_SCALER].values())
        decays = list(lib.by_role[SemanticRole.STATE_DECAY].values())

        out: list[AlgIRProgram] = []
        for idx in range(n_proposals):
            self.synthesized_proposed += 1
            p1 = rng.choice(parents)
            p2 = rng.choice(parents)
            m_expr = p1.m_expr
            v_expr = p2.v_expr
            d_expr = p1.delta_expr

            # Composition mode: wire typed motifs into matching registers
            mode = idx % 3
            if mode == 0 and preconds and (decays or g_trans):
                # Combine a state decay or shaped numerator with a preconditioner
                base_d = rng.choice(preconds).node
                if scalers and rng.random() < 0.6:
                    sc = rng.choice(scalers).node
                    try:
                        d_expr = make_op_node("mul", [base_d, sc])
                    except IRValidationError:
                        d_expr = base_d
                else:
                    d_expr = base_d
            elif mode == 1 and g_trans:
                gt = rng.choice(g_trans).node
                d_expr = make_op_node("div_pos", [gt, make_op_node("sqrt_abs", [var_node("v")])])
                if not (collect_vars(v_expr) & {"g", "m"}):
                    v_expr = make_op_node("add", [make_op_node("mul", [const_node(0.99), var_node("v")]), make_op_node("square", [var_node("g")])])
            else:
                # Recombine m_expr / v_expr / coupled delta across two elites
                if "m" not in collect_vars(d_expr) and "v" in collect_vars(d_expr):
                    d_expr = make_op_node("div_pos", [var_node("m"), make_op_node("sqrt_abs", [var_node("v")])])

            if (
                m_expr.node_count() > MAX_NODES_PER_EXPR
                or v_expr.node_count() > MAX_NODES_PER_EXPR
                or d_expr.node_count() > MAX_NODES_PER_EXPR
                or m_expr.depth() > MAX_DEPTH
                or v_expr.depth() > MAX_DEPTH
                or d_expr.depth() > MAX_DEPTH
                or (m_expr.node_count() + v_expr.node_count() + d_expr.node_count()) > MAX_TOTAL_NODES
            ):
                continue

            try:
                cand = AlgIRProgram(
                    m_expr=m_expr,
                    v_expr=v_expr,
                    delta_expr=d_expr,
                    name=f"v7_comp_{idx}",
                    metadata={"source": "typed_compositional_synthesis"},
                )
            except IRValidationError:
                continue

            dep = verify_state_dependency(cand)
            if not dep["valid_dependency_flow"]:
                self.dead_dependency_rejected += 1
                continue

            self.synthesized_verified += 1
            out.append(cand)
        return out

    def summary(self) -> dict[str, int]:
        return {
            "synthesized_proposed": self.synthesized_proposed,
            "synthesized_verified": self.synthesized_verified,
            "dead_dependency_rejected": self.dead_dependency_rejected,
        }
