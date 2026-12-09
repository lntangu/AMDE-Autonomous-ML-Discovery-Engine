"""Bounded Equality Saturation E-Graph and Behavioral Probe for AlgIR.

Collapses algebraic equivalences (commutativity, associativity, neutral elements,
involutions, idempotence, closed scalar constant folding) into minimal canonical ASTs
and computes a 3-trajectory behavioral fingerprint + 4D phenotypic descriptor.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from itertools import product

import numpy as np

from .ir import (
    BINARY_ELEMENTWISE_OPS,
    COMMUTATIVE_OPS,
    MAX_ABS_CONST,
    MAX_DEPTH,
    MAX_NODES_PER_EXPR,
    REDUCTION_UNARY_OPS,
    AlgIRProgram,
    CandidateDivergenceError,
    IRNode,
    IRType,
    OptimizerState,
    const_node,
    eval_ir_node,
    make_op_node,
    step_program,
    var_node,
)


@dataclass(frozen=True)
class ENode:
    op: str
    ir_type: IRType
    children: tuple[int, ...] = ()
    value: Optional[float] = None
    name: Optional[str] = None


class EGraph:
    """Pure-Python Union-Find congruence-closure E-Graph with bounded saturation."""

    def __init__(self, max_eclasses: int = 512) -> None:
        self.max_eclasses = max_eclasses
        self.parent: list[int] = []
        self.eclasses: dict[int, list[ENode]] = {}
        self.hashcons: dict[ENode, int] = {}

    def find(self, eid: int) -> int:
        while self.parent[eid] != eid:
            self.parent[eid] = self.parent[self.parent[eid]]
            eid = self.parent[eid]
        return eid

    def _canonical_enode(self, enode: ENode) -> ENode:
        c_children = tuple(self.find(c) for c in enode.children)
        if enode.op in COMMUTATIVE_OPS and len(c_children) == 2 and c_children[0] > c_children[1]:
            c_children = (c_children[1], c_children[0])
        return ENode(
            op=enode.op,
            ir_type=enode.ir_type,
            children=c_children,
            value=enode.value,
            name=enode.name,
        )

    def add_enode(self, enode: ENode) -> int:
        canon = self._canonical_enode(enode)
        if canon in self.hashcons:
            return self.find(self.hashcons[canon])
        eid = len(self.parent)
        self.parent.append(eid)
        self.eclasses[eid] = [canon]
        self.hashcons[canon] = eid
        return eid

    def merge(self, id1: int, id2: int) -> int:
        r1, r2 = self.find(id1), self.find(id2)
        if r1 == r2:
            return r1
        if r1 > r2:
            r1, r2 = r2, r1
        self.parent[r2] = r1
        self.eclasses[r1].extend(self.eclasses.pop(r2, []))
        return r1

    def add_ir(self, node: IRNode) -> int:
        if node.op == "const":
            val = round(float(node.value or 0.0), 12)
            if val == -0.0:
                val = 0.0
            return self.add_enode(ENode(op="const", ir_type=IRType.SCALAR, value=val))
        if node.op == "var":
            return self.add_enode(ENode(op="var", ir_type=node.ir_type, name=node.name))
        child_ids = tuple(self.add_ir(arg) for arg in node.args)
        return self.add_enode(ENode(op=node.op, ir_type=node.ir_type, children=child_ids))

    def rebuild(self) -> None:
        changed = True
        while changed:
            changed = False
            new_hashcons: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for root in list(self.eclasses.keys()):
                real_root = self.find(root)
                nodes = self.eclasses.get(root, [])
                deduped: list[ENode] = []
                seen_local: set[ENode] = set()
                for n in nodes:
                    cn = self._canonical_enode(n)
                    if cn in new_hashcons:
                        existing = self.find(new_hashcons[cn])
                        if existing != real_root:
                            merges.append((real_root, existing))
                            changed = True
                    else:
                        new_hashcons[cn] = real_root
                    if cn not in seen_local:
                        seen_local.add(cn)
                        deduped.append(cn)
                self.eclasses[root] = deduped
            self.hashcons = new_hashcons
            for a, b in merges:
                self.merge(a, b)

    def _const_val(self, eid: int) -> Optional[float]:
        for en in self.eclasses.get(self.find(eid), ()):
            if en.op == "const":
                return en.value
        return None

    def _is_zero(self, eid: int) -> bool:
        v = self._const_val(eid)
        return v is not None and abs(v) <= 1e-12

    def _is_one(self, eid: int) -> bool:
        v = self._const_val(eid)
        return v is not None and abs(v - 1.0) <= 1e-12

    def _is_neg_one(self, eid: int) -> bool:
        v = self._const_val(eid)
        return v is not None and abs(v + 1.0) <= 1e-12

    def saturate(self, max_iters: int = 4) -> None:
        """Applies sound algebraic rewrites and congruence closure up to bounded iterations."""
        for _ in range(max_iters):
            if len(self.eclasses) >= self.max_eclasses:
                break
            merges: list[tuple[int, int]] = []
            zero_eid: Optional[int] = None

            def get_zero() -> int:
                nonlocal zero_eid
                if zero_eid is None:
                    zero_eid = self.add_enode(ENode(op="const", ir_type=IRType.SCALAR, value=0.0))
                return self.find(zero_eid)

            for eid in list(self.eclasses.keys()):
                if len(self.eclasses) >= self.max_eclasses:
                    break
                root = self.find(eid)
                nodes = list(self.eclasses.get(root, ()))
                for en in nodes:
                    # 1. Closed scalar constant folding
                    if en.children and en.ir_type == IRType.SCALAR and all(self._const_val(c) is not None for c in en.children):
                        c_args = tuple(const_node(float(self._const_val(c))) for c in en.children)  # type: ignore[arg-type]
                        try:
                            folded = float(eval_ir_node(make_op_node(en.op, c_args), {}))
                            if math.isfinite(folded) and abs(folded) <= MAX_ABS_CONST:
                                f_eid = self.add_enode(ENode(op="const", ir_type=IRType.SCALAR, value=round(folded, 12)))
                                merges.append((root, f_eid))
                                continue
                        except Exception:
                            pass

                    # 2. Unary involutions & idempotence
                    if len(en.children) == 1:
                        c0 = self.find(en.children[0])
                        c0_nodes = self.eclasses.get(c0, ())
                        if en.op == "neg":
                            for inner in c0_nodes:
                                if inner.op == "neg":
                                    merges.append((root, inner.children[0]))
                        elif en.op == "abs":
                            for inner in c0_nodes:
                                if inner.op in ("abs", "neg", "square"):
                                    if inner.op == "abs":
                                        merges.append((root, c0))
                                    elif inner.op == "neg":
                                        merges.append((root, self.add_enode(ENode(op="abs", ir_type=en.ir_type, children=(inner.children[0],)))))
                                    elif inner.op == "square":
                                        merges.append((root, c0))
                        elif en.op == "sign":
                            for inner in c0_nodes:
                                if inner.op == "sign":
                                    merges.append((root, c0))
                        elif en.op == "square":
                            for inner in c0_nodes:
                                if inner.op in ("neg", "abs"):
                                    merges.append((root, self.add_enode(ENode(op="square", ir_type=en.ir_type, children=(inner.children[0],)))))
                        elif en.op == "sqrt_abs":
                            for inner in c0_nodes:
                                if inner.op == "square":
                                    merges.append((root, self.add_enode(ENode(op="abs", ir_type=en.ir_type, children=(inner.children[0],)))))
                        elif en.op == "clip_unit":
                            for inner in c0_nodes:
                                if inner.op in ("clip_unit", "sign", "tanh", "softsign"):
                                    merges.append((root, c0))
                        elif en.op in ("mean_abs", "max_abs", "l2_norm") and self._is_zero(c0):
                            merges.append((root, get_zero()))

                    # 3. Binary rules (identities, self-reductions, associativity)
                    elif len(en.children) == 2:
                        a, b = self.find(en.children[0]), self.find(en.children[1])
                        if en.op == "add":
                            if self._is_zero(b):
                                merges.append((root, a))
                            elif self._is_zero(a):
                                merges.append((root, b))
                            elif a == b and en.ir_type == IRType.SCALAR:
                                two = self.add_enode(ENode(op="const", ir_type=IRType.SCALAR, value=2.0))
                                merges.append((root, self.add_enode(ENode(op="mul", ir_type=en.ir_type, children=(two, a)))))
                            else:
                                # a + neg(a) == 0
                                for nb in self.eclasses.get(b, ()):
                                    if nb.op == "neg" and self.find(nb.children[0]) == a:
                                        merges.append((root, get_zero()))
                                for na in self.eclasses.get(a, ()):
                                    if na.op == "neg" and self.find(na.children[0]) == b:
                                        merges.append((root, get_zero()))
                                    # Associativity: (x + y) + b == x + (y + b)
                                    if na.op == "add" and len(self.eclasses) < self.max_eclasses:
                                        x_id, y_id = self.find(na.children[0]), self.find(na.children[1])
                                        yb = self.add_enode(ENode(op="add", ir_type=IRType.VEC if (self._eclass_type(y_id) == IRType.VEC or self._eclass_type(b) == IRType.VEC) else IRType.SCALAR, children=(y_id, b)))
                                        merges.append((root, self.add_enode(ENode(op="add", ir_type=en.ir_type, children=(x_id, yb)))))
                        elif en.op == "sub":
                            if self._is_zero(b):
                                merges.append((root, a))
                            elif a == b:
                                merges.append((root, get_zero()))
                            elif self._is_zero(a):
                                merges.append((root, self.add_enode(ENode(op="neg", ir_type=en.ir_type, children=(b,)))))
                        elif en.op == "mul":
                            if self._is_one(b):
                                merges.append((root, a))
                            elif self._is_one(a):
                                merges.append((root, b))
                            elif self._is_zero(a) or self._is_zero(b):
                                merges.append((root, get_zero()))
                            elif self._is_neg_one(b):
                                merges.append((root, self.add_enode(ENode(op="neg", ir_type=en.ir_type, children=(a,)))))
                            elif self._is_neg_one(a):
                                merges.append((root, self.add_enode(ENode(op="neg", ir_type=en.ir_type, children=(b,)))))
                            else:
                                for na in self.eclasses.get(a, ()):
                                    if na.op == "mul" and len(self.eclasses) < self.max_eclasses:
                                        x_id, y_id = self.find(na.children[0]), self.find(na.children[1])
                                        yb = self.add_enode(ENode(op="mul", ir_type=IRType.VEC if (self._eclass_type(y_id) == IRType.VEC or self._eclass_type(b) == IRType.VEC) else IRType.SCALAR, children=(y_id, b)))
                                        merges.append((root, self.add_enode(ENode(op="mul", ir_type=en.ir_type, children=(x_id, yb)))))
                        elif en.op in ("max", "min"):
                            if a == b:
                                merges.append((root, a))

                    # 4. Ternary rules (lerp)
                    elif len(en.children) == 3 and en.op == "lerp":
                        a, b, w = self.find(en.children[0]), self.find(en.children[1]), self.find(en.children[2])
                        if a == b:
                            merges.append((root, a))
                        elif self._is_zero(w):
                            merges.append((root, a))
                        elif self._is_one(w):
                            merges.append((root, b))

            if not merges:
                break
            any_new = False
            for r1, r2 in merges:
                if self.find(r1) != self.find(r2):
                    self.merge(r1, r2)
                    any_new = True
            self.rebuild()
            if not any_new:
                break

    def _eclass_type(self, eid: int) -> IRType:
        for en in self.eclasses.get(self.find(eid), ()):
            return en.ir_type
        return IRType.SCALAR

    def extract(self, root_eid: int, required_type: Optional[IRType] = None) -> IRNode:
        """Extracts the smallest lexicographically canonical AST per reachable (e-class, IRType)."""
        root = self.find(root_eid)
        best: dict[tuple[int, IRType], tuple[int, int, str, IRNode]] = {}
        changed = True
        while changed:
            changed = False
            for eid, enodes in self.eclasses.items():
                cur_root = self.find(eid)
                for en in enodes:
                    if not en.children:
                        if en.op == "const":
                            cands = [const_node(float(en.value or 0.0))]
                        elif en.op == "var":
                            cands = [var_node(str(en.name))]
                        else:
                            continue
                    else:
                        child_pools: list[list[IRNode]] = []
                        missing_child = False
                        for c in en.children:
                            cr = self.find(c)
                            if en.op in REDUCTION_UNARY_OPS:
                                opts = [best[(cr, IRType.VEC)][3]] if (cr, IRType.VEC) in best else []
                            else:
                                opts = [
                                    best[(cr, t)][3]
                                    for t in (IRType.SCALAR, IRType.VEC)
                                    if (cr, t) in best
                                ]
                            if not opts:
                                missing_child = True
                                break
                            child_pools.append(opts)
                        if missing_child:
                            continue

                        cands = []
                        for child_combo in product(*child_pools):
                            child_nodes = list(child_combo)
                            if en.op in COMMUTATIVE_OPS and len(child_nodes) == 2:
                                c0, c1 = child_nodes[0], child_nodes[1]
                                if (c0.node_count(), c0.depth(), c0.canonical_json()) > (
                                    c1.node_count(),
                                    c1.depth(),
                                    c1.canonical_json(),
                                ):
                                    child_nodes = [c1, c0]
                            try:
                                cands.append(make_op_node(en.op, child_nodes))
                            except Exception:
                                continue

                    for cand_node in cands:
                        if cand_node.depth() > MAX_DEPTH or cand_node.node_count() > MAX_NODES_PER_EXPR:
                            continue
                        key = (cur_root, cand_node.ir_type)
                        score = (
                            cand_node.node_count(),
                            cand_node.depth(),
                            cand_node.canonical_json(),
                            cand_node,
                        )
                        prev = best.get(key)
                        if prev is None or score[:3] < prev[:3]:
                            best[key] = score
                            changed = True

        candidates_for_root: list[tuple[int, int, str, IRNode]] = []
        if required_type == IRType.SCALAR and (root, IRType.SCALAR) in best:
            return best[(root, IRType.SCALAR)][3]
        for t in (IRType.SCALAR, IRType.VEC):
            if (root, t) in best:
                candidates_for_root.append(best[(root, t)])
        if not candidates_for_root:
            raise ValueError("Failed to extract valid IRNode from EGraph")
        candidates_for_root.sort(key=lambda item: item[:3])
        return candidates_for_root[0][3]


def canonicalize_ir_node(node: IRNode, max_iters: int = 4, max_eclasses: int = 512) -> IRNode:
    """Runs bounded E-Graph saturation and extracts the canonical minimal equivalent IRNode."""
    eg = EGraph(max_eclasses=max_eclasses)
    root = eg.add_ir(node)
    eg.saturate(max_iters=max_iters)
    try:
        return eg.extract(root, required_type=node.ir_type)
    except ValueError:
        return node


def canonicalize_program(
    program: AlgIRProgram,
    *,
    max_iters: int = 4,
    max_eclasses: int = 512,
) -> tuple[AlgIRProgram, str]:
    """Canonicalizes all three register/update expressions via E-Graph saturation."""
    m_c = canonicalize_ir_node(program.m_expr, max_iters=max_iters, max_eclasses=max_eclasses)
    v_c = canonicalize_ir_node(program.v_expr, max_iters=max_iters, max_eclasses=max_eclasses)
    d_c = canonicalize_ir_node(program.delta_expr, max_iters=max_iters, max_eclasses=max_eclasses)
    canon_prog = AlgIRProgram(
        m_expr=m_c,
        v_expr=v_c,
        delta_expr=d_c,
        name=program.name,
        metadata=dict(program.metadata),
    )
    return canon_prog, canon_prog.structural_hash()


@dataclass(frozen=True)
class ProbeResult:
    valid: bool
    behavioral_hash: str
    descriptor: tuple[float, float, float, float]
    failure_reason: Optional[str] = None


class BehavioralProbe:
    """Deterministic 3-trajectory probe computing behavioral hash & 4D QD descriptor."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        rng = np.random.RandomState(2026)
        self.init_x = rng.randn(dim).astype(np.float64) * 0.5
        self.small_grads = [rng.randn(dim) * 0.05 for _ in range(5)]
        scale = np.geomspace(0.01, 20.0, num=dim)
        self.aniso_grads = [rng.randn(dim) * scale for _ in range(5)]
        base_osc = rng.randn(dim) * 1.5
        self.osc_grads = [((-1) ** k) * base_osc * (0.9 ** k) for k in range(5)]
        self.sym_grad = (
            np.linspace(-1.2, 1.4, num=dim, dtype=np.float64)
            if dim > 1
            else np.array([1.0], dtype=np.float64)
        )

    def probe(self, program: AlgIRProgram, *, backend: Optional[str] = None) -> ProbeResult:
        compiled = None
        if backend != "reference_ast":
            from .backends import compile_program

            compiled = compile_program(program)
        signatures: list[str] = []
        deltas_small: list[np.ndarray] = []
        deltas_large: list[np.ndarray] = []
        sign_match_scores: list[float] = []
        m_ratios: list[float] = []

        trajectories = [
            ("small", self.small_grads),
            ("aniso", self.aniso_grads),
            ("osc", self.osc_grads),
        ]
        try:
            for label, grads in trajectories:
                x = self.init_x.copy()
                state = OptimizerState.zeros_like(x)
                for step_i, g in enumerate(grads):
                    x, state, delta = step_program(program, state, g, x, lr=0.03, backend=backend, compiled=compiled)
                    # Quantize log-magnitude signed delta for coarse numerical behavior hashing
                    mag = np.round(np.sign(delta) * np.log1p(np.abs(delta)), 3)
                    signatures.append(f"{label}:{step_i}:{mag.tolist()}")
                    if label == "small":
                        deltas_small.append(delta)
                    elif label == "aniso":
                        deltas_large.append(delta)
                    # Behavioral traits
                    uniq_abs = len(np.unique(np.round(np.abs(delta), 3)))
                    sign_dom = 1.0 - min(1.0, (uniq_abs - 1) / max(1, self.dim - 1))
                    sign_match_scores.append(sign_dom)
                    m_norm = float(np.sqrt(np.mean(state.m * state.m)))
                    g_norm = float(np.sqrt(np.mean(g * g)))
                    m_ratios.append(min(1.0, abs(m_norm - g_norm) / (g_norm + 1e-6)))

            # Reject completely inert updates (delta identically zero across all probes)
            mean_small = float(np.mean([np.mean(np.abs(d)) for d in deltas_small]))
            mean_large = float(np.mean([np.mean(np.abs(d)) for d in deltas_large]))
            if mean_small < 1e-9 and mean_large < 1e-9:
                return ProbeResult(
                    valid=False,
                    behavioral_hash="",
                    descriptor=(0.0, 0.0, 0.0, 0.0),
                    failure_reason="InertZeroUpdate",
                )

            # 1. Zero-gradient stationarity check at origin state: delta(0, 0, 0, 0) must be ~0
            x_zero = np.zeros(self.dim, dtype=np.float64)
            st_zero = OptimizerState.zeros_like(x_zero)
            _, _, d_zero = step_program(program, st_zero, x_zero, x_zero, lr=0.03, backend=backend, compiled=compiled)
            if float(np.max(np.abs(d_zero))) > 1e-3:
                return ProbeResult(
                    valid=False,
                    behavioral_hash="",
                    descriptor=(0.0, 0.0, 0.0, 0.0),
                    failure_reason="NonStationaryAtZeroGrad",
                )

            # 2. Two-step symmetric gradient descent alignment check (+g vs -g)
            xp, stp = x_zero.copy(), OptimizerState.zeros_like(x_zero)
            xp, stp, dp1 = step_program(program, stp, self.sym_grad, xp, lr=0.03, backend=backend, compiled=compiled)
            _, _, dp2 = step_program(program, stp, self.sym_grad, xp, lr=0.03, backend=backend, compiled=compiled)
            dp_sum = dp1 + dp2

            xn, stn = x_zero.copy(), OptimizerState.zeros_like(x_zero)
            xn, stn, dn1 = step_program(program, stn, -self.sym_grad, xn, lr=0.03, backend=backend, compiled=compiled)
            _, _, dn2 = step_program(program, stn, -self.sym_grad, xn, lr=0.03, backend=backend, compiled=compiled)
            dn_sum = dn1 + dn2

            norm_g = float(np.linalg.norm(self.sym_grad))
            norm_p = float(np.linalg.norm(dp_sum))
            norm_n = float(np.linalg.norm(dn_sum))
            align_pos = float(np.dot(dp_sum, self.sym_grad)) / (norm_p * norm_g + 1e-12)
            align_neg = float(np.dot(dn_sum, -self.sym_grad)) / (norm_n * norm_g + 1e-12)
            if align_pos <= 1e-3 or align_neg <= 1e-3:
                return ProbeResult(
                    valid=False,
                    behavioral_hash="",
                    descriptor=(0.0, 0.0, 0.0, 0.0),
                    failure_reason="AsymmetricOrNonDescent",
                )
        except (CandidateDivergenceError, ValueError, ArithmeticError) as exc:
            return ProbeResult(
                valid=False,
                behavioral_hash="",
                descriptor=(0.0, 0.0, 0.0, 0.0),
                failure_reason=f"{type(exc).__name__}: {exc}",
            )

        b_hash = hashlib.sha256("|".join(signatures).encode("utf-8")).hexdigest()
        complexity_norm = min(1.0, max(0.0, (program.total_nodes() - 3) / 45.0))
        sign_dominance = float(np.mean(sign_match_scores))
        # Scale adaptivity: ratio between small-grad and large-grad update norms
        ratio = mean_large / (mean_small + 1e-8)
        scale_adaptivity = 1.0 - min(1.0, math.log1p(min(ratio, 200.0)) / math.log1p(200.0))
        memory_persistence = float(np.mean(m_ratios))
        descriptor = (
            round(complexity_norm, 4),
            round(sign_dominance, 4),
            round(scale_adaptivity, 4),
            round(memory_persistence, 4),
        )
        return ProbeResult(valid=True, behavioral_hash=b_hash, descriptor=descriptor)
