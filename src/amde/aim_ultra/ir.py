"""Typed, bounded, data-only AlgIR v2 DSL, static cost checker, canonicalizer, and backends.

Strictly zero eval/exec/arbitrary imports and zero eager torch/sklearn/lightgbm imports.
Wire-compatible with AMDE v6 AlgIR for scalar-weight lerp and standard ops; vector-weight lerp is an AIM ULTRA v2 extension.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contracts import (
    BackendKind,
    BackendRecord,
    CandidateDivergenceError,
    CanonicalRecord,
    InvalidCandidateError,
    SCHEMA_VERSION,
    StaticCostLimitError,
    StaticCostReport,
    require_non_empty_str,
    sha256_canonical,
)

IR_VERSION = "2.0.0"
OPERATOR_CONTRACT_VERSION = "2.0.0"

EPS = 1e-8
MAX_ABS_CONST = 1e4
MAX_ABS_VALUE = 1e12
MAX_NODES_PER_EXPR = 32
MAX_TOTAL_NODES = 72
MAX_DEPTH = 9
MAX_VECTOR_DIM = 4096


class IRType(str, Enum):
    SCALAR = "scalar"
    VEC = "vec"


VEC_VARS: frozenset[str] = frozenset({"g", "x", "m", "v", "prev_g", "prev_x"})
SCALAR_VARS: frozenset[str] = frozenset({"t", "lr", "gn", "xn"})
ALL_VARS: frozenset[str] = VEC_VARS | SCALAR_VARS


@dataclass(frozen=True)
class OperatorSpec(CanonicalRecord):
    """Versioned semantic contract for a single AlgIR operator."""

    name: str
    arity: int
    kind: str  # unary | reduction_unary | reduction_binary | binary | ternary
    commutative: bool
    cost_weight: int
    domain_guard: str
    semantics_summary: str
    contract_version: str = OPERATOR_CONTRACT_VERSION


OPERATOR_REGISTRY: dict[str, OperatorSpec] = {
    "neg": OperatorSpec("neg", 1, "unary", False, 1, "total", "-a"),
    "abs": OperatorSpec("abs", 1, "unary", False, 1, "total", "|a|"),
    "sign": OperatorSpec("sign", 1, "unary", False, 1, "total", "1 if a>0, -1 if a<0, else 0"),
    "sqrt_abs": OperatorSpec("sqrt_abs", 1, "unary", False, 4, "total", "sqrt(|a|)"),
    "rsqrt_safe": OperatorSpec("rsqrt_safe", 1, "unary", False, 5, "eps=1e-8", "1 / sqrt(|a| + eps)"),
    "square": OperatorSpec("square", 1, "unary", False, 1, "clamp [-1e6,1e6]", "clamp(a)^2"),
    "tanh": OperatorSpec("tanh", 1, "unary", False, 6, "total", "tanh(a)"),
    "softsign": OperatorSpec("softsign", 1, "unary", False, 3, "total", "a / (1 + |a|)"),
    "log1p_abs": OperatorSpec("log1p_abs", 1, "unary", False, 6, "total", "log(1 + |a|)"),
    "clip_unit": OperatorSpec("clip_unit", 1, "unary", False, 1, "total", "clip(a, -1, 1)"),
    "exp_neg": OperatorSpec("exp_neg", 1, "unary", False, 6, "clamp |a|<=80", "exp(-min(|a|, 80))"),
    "rms_norm": OperatorSpec("rms_norm", 1, "reduction_unary", False, 5, "vec->scalar, eps=1e-8", "sqrt(mean(a^2)+eps)"),
    "mean_abs": OperatorSpec("mean_abs", 1, "reduction_unary", False, 3, "vec->scalar", "mean(|a|)"),
    "max_abs": OperatorSpec("max_abs", 1, "reduction_unary", False, 3, "vec->scalar", "max(|a|)"),
    "mean_dot": OperatorSpec("mean_dot", 2, "reduction_binary", True, 4, "vec,vec->scalar", "mean(a*b)"),
    "add": OperatorSpec("add", 2, "binary", True, 1, "total", "a + b"),
    "sub": OperatorSpec("sub", 2, "binary", False, 1, "total", "a - b"),
    "mul": OperatorSpec("mul", 2, "binary", True, 1, "total", "a * b"),
    "div_pos": OperatorSpec("div_pos", 2, "binary", False, 3, "denom |b|+eps", "a / (|b| + eps)"),
    "max": OperatorSpec("max", 2, "binary", True, 1, "total", "max(a, b)"),
    "min": OperatorSpec("min", 2, "binary", True, 1, "total", "min(a, b)"),
    "clip_sym": OperatorSpec("clip_sym", 2, "binary", False, 2, "bound=|b|+eps", "clip(a, -(|b|+eps), |b|+eps)"),
    "lerp": OperatorSpec("lerp", 3, "ternary", False, 3, "weight clip [0,1]", "(1-w)*a + w*b"),
}

TRANSCENDENTAL_OPS: frozenset[str] = frozenset({"sqrt_abs", "rsqrt_safe", "tanh", "log1p_abs", "exp_neg"})
REDUCTION_OPS: frozenset[str] = frozenset({"rms_norm", "mean_abs", "max_abs", "mean_dot"})
COMMUTATIVE_OPS: frozenset[str] = frozenset(name for name, spec in OPERATOR_REGISTRY.items() if spec.commutative)


def operator_registry_digest() -> str:
    return sha256_canonical({k: v.to_dict() for k, v in OPERATOR_REGISTRY.items()})


def _infer_type(op: str, args: Sequence[AlgIRNode]) -> IRType:
    if op not in OPERATOR_REGISTRY:
        raise InvalidCandidateError(f"Unsupported AlgIR op: {op!r}")
    spec = OPERATOR_REGISTRY[op]
    if len(args) != spec.arity:
        raise InvalidCandidateError(f"Op {op!r} expects {spec.arity} args, got {len(args)}")
    if spec.kind == "unary":
        return args[0].ir_type
    if spec.kind == "reduction_unary":
        if args[0].ir_type != IRType.VEC:
            raise InvalidCandidateError(f"Op {op!r} requires VEC input, got {args[0].ir_type.value}")
        return IRType.SCALAR
    if spec.kind == "reduction_binary":
        if args[0].ir_type != IRType.VEC or args[1].ir_type != IRType.VEC:
            raise InvalidCandidateError(f"Op {op!r} requires (VEC, VEC) inputs")
        return IRType.SCALAR
    if any(a.ir_type == IRType.VEC for a in args):
        return IRType.VEC
    return IRType.SCALAR


@dataclass(frozen=True)
class StaticCostLimits(CanonicalRecord):
    max_nodes_per_expr: int = MAX_NODES_PER_EXPR
    max_total_nodes: int = MAX_TOTAL_NODES
    max_depth: int = MAX_DEPTH
    max_flops_per_elem: int = 160
    max_reductions: int = 12
    max_transcendentals: int = 16


@dataclass(frozen=True)
class AlgIRNode:
    """Immutable, strictly typed node in a bounded AlgIR expression DAG."""

    op: str
    ir_type: IRType
    args: tuple["AlgIRNode", ...] = ()
    value: float | None = field(default=None, compare=False, hash=False)
    name: str | None = None
    _value_hex: str | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.op == "const":
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise InvalidCandidateError(f"const value must be numeric (not bool), got {type(self.value).__name__}")
            val = float(self.value)
            if not math.isfinite(val) or abs(val) > MAX_ABS_CONST:
                raise InvalidCandidateError(f"const out of bounds [-{MAX_ABS_CONST}, {MAX_ABS_CONST}]: {val}")
            if self.ir_type != IRType.SCALAR or self.args:
                raise InvalidCandidateError("const must be a nullary SCALAR node")
            object.__setattr__(self, "value", 0.0 if val == 0.0 else val)
            object.__setattr__(self, "_value_hex", float(self.value).hex())
        elif self.op == "var":
            if self.args or not isinstance(self.name, str):
                raise InvalidCandidateError("var must be a nullary node with string name")
            expected = IRType.VEC if self.name in VEC_VARS else (IRType.SCALAR if self.name in SCALAR_VARS else None)
            if expected is None:
                raise InvalidCandidateError(f"Unknown AlgIR variable: {self.name!r}")
            if self.ir_type != expected:
                raise InvalidCandidateError(f"Variable {self.name!r} has type {expected.value}, got {self.ir_type.value}")
            object.__setattr__(self, "_value_hex", None)
        else:
            inferred = _infer_type(self.op, self.args)
            if self.ir_type != inferred:
                raise InvalidCandidateError(f"Op {self.op!r} inferred type {inferred.value}, got {self.ir_type.value}")
            object.__setattr__(self, "_value_hex", None)

    def node_count(self) -> int:
        return 1 + sum(a.node_count() for a in self.args)

    def depth(self) -> int:
        return 1 if not self.args else 1 + max(a.depth() for a in self.args)

    def to_dict(self) -> dict[str, Any]:
        if self.op == "const":
            return {"op": "const", "type": self.ir_type.value, "value": float(self.value or 0.0)}
        if self.op == "var":
            return {"op": "var", "type": self.ir_type.value, "name": str(self.name)}
        return {"op": self.op, "type": self.ir_type.value, "args": [a.to_dict() for a in self.args]}

    def canonical_json(self) -> str:
        from .contracts import strict_canonical_json

        return strict_canonical_json(self.to_dict())

    def to_pretty(self) -> str:
        if self.op == "const":
            return f"{float(self.value or 0.0):.6g}"
        if self.op == "var":
            return str(self.name)
        return f"{self.op}({', '.join(a.to_pretty() for a in self.args)})"

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        _depth: int = 1,
        _node_budget: list[int] | None = None,
    ) -> "AlgIRNode":
        if _node_budget is None:
            _node_budget = [0]
        _node_budget[0] += 1
        if _node_budget[0] > MAX_TOTAL_NODES * 4:
            raise InvalidCandidateError(f"Expression node count exceeds safe parse cap {MAX_TOTAL_NODES * 4}")
        if _depth > MAX_DEPTH + 4:
            raise InvalidCandidateError(f"Expression nesting exceeds safe parse depth {MAX_DEPTH + 4}")
        if not isinstance(raw, Mapping):
            raise InvalidCandidateError(f"AlgIR node must be mapping, got {type(raw).__name__}")
        op = raw.get("op")
        if op == "const":
            allowed_keys = {"op", "type", "value"}
            extra = set(raw.keys()) - allowed_keys
            if extra:
                raise InvalidCandidateError(f"Unexpected keys in const node: {sorted(extra)}")
            if "value" not in raw:
                raise InvalidCandidateError("const node missing 'value'")
            node = cls(op="const", ir_type=IRType.SCALAR, value=raw["value"])
            if "type" in raw and raw["type"] != IRType.SCALAR.value:
                raise InvalidCandidateError(f"const node type must be scalar, got {raw['type']!r}")
            return node
        if op == "var":
            allowed_keys = {"op", "type", "name"}
            extra = set(raw.keys()) - allowed_keys
            if extra:
                raise InvalidCandidateError(f"Unexpected keys in var node: {sorted(extra)}")
            name = raw.get("name")
            if not isinstance(name, str) or name not in ALL_VARS:
                raise InvalidCandidateError(f"Unknown AlgIR variable: {name!r}")
            expected = IRType.VEC if name in VEC_VARS else IRType.SCALAR
            if "type" in raw and raw["type"] != expected.value:
                raise InvalidCandidateError(f"var {name!r} type mismatch: expected {expected.value}, got {raw['type']!r}")
            return cls(op="var", ir_type=expected, name=name)
        if not isinstance(op, str) or op not in OPERATOR_REGISTRY:
            raise InvalidCandidateError(f"Unsupported AlgIR op: {op!r}")
        allowed_keys = {"op", "type", "args"}
        extra = set(raw.keys()) - allowed_keys
        if extra:
            raise InvalidCandidateError(f"Unexpected keys in op node {op!r}: {sorted(extra)}")
        raw_args = raw.get("args")
        if not isinstance(raw_args, (list, tuple)):
            raise InvalidCandidateError(f"op {op!r} args must be list/tuple")
        args = tuple(cls.from_dict(a, _depth=_depth + 1, _node_budget=_node_budget) for a in raw_args)
        inferred = _infer_type(op, args)
        if "type" in raw and raw["type"] != inferred.value:
            raise InvalidCandidateError(f"op {op!r} type mismatch: expected {inferred.value}, got {raw['type']!r}")
        return cls(op=op, ir_type=inferred, args=args)


def const_node(value: float) -> AlgIRNode:
    return AlgIRNode(op="const", ir_type=IRType.SCALAR, value=value)


def var_node(name: str) -> AlgIRNode:
    if name in VEC_VARS:
        return AlgIRNode(op="var", ir_type=IRType.VEC, name=name)
    if name in SCALAR_VARS:
        return AlgIRNode(op="var", ir_type=IRType.SCALAR, name=name)
    raise InvalidCandidateError(f"Unknown AlgIR variable: {name!r}")


def op_node(op: str, *args: AlgIRNode) -> AlgIRNode:
    return AlgIRNode(op=op, ir_type=_infer_type(op, args), args=args)


@dataclass(frozen=True)
class AlgIRProgram:
    """Typed stateful iterative optimizer program over registers (m, v, delta)."""

    m_expr: AlgIRNode
    v_expr: AlgIRNode
    delta_expr: AlgIRNode
    name: str = "candidate"
    ir_version: str = IR_VERSION
    operator_contract_version: str = OPERATOR_CONTRACT_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_non_empty_str(self.name, "name", max_len=128)
        if self.ir_version != IR_VERSION:
            raise InvalidCandidateError(f"Unsupported ir_version {self.ir_version!r}; expected {IR_VERSION!r}")
        if self.operator_contract_version != OPERATOR_CONTRACT_VERSION:
            raise InvalidCandidateError(
                f"Unsupported operator_contract_version {self.operator_contract_version!r}; "
                f"expected {OPERATOR_CONTRACT_VERSION!r}"
            )
        if not isinstance(self.metadata, Mapping):
            raise InvalidCandidateError("metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))

    def total_nodes(self) -> int:
        return self.m_expr.node_count() + self.v_expr.node_count() + self.delta_expr.node_count()

    def to_dict(self, *, include_metadata: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ir_version": self.ir_version,
            "operator_contract_version": self.operator_contract_version,
            "name": self.name,
            "m_expr": self.m_expr.to_dict(),
            "v_expr": self.v_expr.to_dict(),
            "delta_expr": self.delta_expr.to_dict(),
        }
        if include_metadata:
            payload["metadata"] = dict(self.metadata)
        return payload

    def to_v6_dict(self) -> dict[str, Any]:
        """Export dict compatible with amde.v6.ir.AlgIRProgram.from_dict()."""
        return {
            "name": self.name,
            "m_expr": self.m_expr.to_dict(),
            "v_expr": self.v_expr.to_dict(),
            "delta_expr": self.delta_expr.to_dict(),
        }

    def structural_hash(self) -> str:
        """Hash semantics only (excludes display name & metadata)."""
        return sha256_canonical(
            {
                "ir_version": self.ir_version,
                "operator_contract_version": self.operator_contract_version,
                "m_expr": self.m_expr.to_dict(),
                "v_expr": self.v_expr.to_dict(),
                "delta_expr": self.delta_expr.to_dict(),
            }
        )

    def describe(self) -> str:
        return (
            f"m' = {self.m_expr.to_pretty()}; "
            f"v' = {self.v_expr.to_pretty()}; "
            f"d = {self.delta_expr.to_pretty()}"
        )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AlgIRProgram":
        if not isinstance(raw, Mapping):
            raise InvalidCandidateError(f"AlgIRProgram must be mapping, got {type(raw).__name__}")
        allowed = {"ir_version", "operator_contract_version", "name", "m_expr", "v_expr", "delta_expr", "metadata"}
        extra = set(raw.keys()) - allowed
        if extra:
            raise InvalidCandidateError(f"Unexpected keys in AlgIRProgram: {sorted(extra)}")
        for req in ("m_expr", "v_expr", "delta_expr"):
            if req not in raw:
                raise InvalidCandidateError(f"AlgIRProgram missing {req!r}")
        from .contracts import scan_forbidden_keys

        scan_forbidden_keys(raw)
        name_val = raw.get("name", "candidate")
        ir_ver = raw.get("ir_version", IR_VERSION)
        op_ver = raw.get("operator_contract_version", OPERATOR_CONTRACT_VERSION)
        meta_val = raw.get("metadata", {})
        if not isinstance(name_val, str):
            raise InvalidCandidateError(f"name must be str, got {type(name_val).__name__}")
        if not isinstance(ir_ver, str):
            raise InvalidCandidateError(f"ir_version must be str, got {type(ir_ver).__name__}")
        if not isinstance(op_ver, str):
            raise InvalidCandidateError(f"operator_contract_version must be str, got {type(op_ver).__name__}")
        if not isinstance(meta_val, Mapping):
            raise InvalidCandidateError(f"metadata must be mapping, got {type(meta_val).__name__}")
        return cls(
            m_expr=AlgIRNode.from_dict(raw["m_expr"]),
            v_expr=AlgIRNode.from_dict(raw["v_expr"]),
            delta_expr=AlgIRNode.from_dict(raw["delta_expr"]),
            name=name_val,
            ir_version=ir_ver,
            operator_contract_version=op_ver,
            metadata=dict(meta_val),
        )


def analyze_static_cost(
    program: AlgIRProgram,
    limits: StaticCostLimits | None = None,
) -> StaticCostReport:
    """Compute static complexity/cost profile and validate against hard limits."""
    lim = limits or StaticCostLimits()
    op_counts: dict[str, int] = {}
    reads: set[str] = set()
    flops = 0
    reductions = 0
    transcendentals = 0
    expr_nodes: list[int] = []
    expr_depths: list[int] = []

    def _walk(node: AlgIRNode) -> None:
        nonlocal flops, reductions, transcendentals
        if node.op == "const":
            op_counts["const"] = op_counts.get("const", 0) + 1
            return
        if node.op == "var":
            op_counts["var"] = op_counts.get("var", 0) + 1
            reads.add(str(node.name))
            return
        spec = OPERATOR_REGISTRY[node.op]
        op_counts[node.op] = op_counts.get(node.op, 0) + 1
        flops += spec.cost_weight
        if node.op in REDUCTION_OPS:
            reductions += 1
        if node.op in TRANSCENDENTAL_OPS:
            transcendentals += 1
        for child in node.args:
            _walk(child)

    for expr in (program.m_expr, program.v_expr, program.delta_expr):
        expr_nodes.append(expr.node_count())
        expr_depths.append(expr.depth())
        _walk(expr)

    total_nodes = sum(expr_nodes)
    max_expr_nodes = max(expr_nodes)
    max_depth = max(expr_depths)
    violations: list[str] = []
    if max_expr_nodes > lim.max_nodes_per_expr:
        violations.append(f"max_expr_nodes={max_expr_nodes} > {lim.max_nodes_per_expr}")
    if total_nodes > lim.max_total_nodes:
        violations.append(f"total_nodes={total_nodes} > {lim.max_total_nodes}")
    if max_depth > lim.max_depth:
        violations.append(f"max_depth={max_depth} > {lim.max_depth}")
    if flops > lim.max_flops_per_elem:
        violations.append(f"estimated_flops_per_elem={flops} > {lim.max_flops_per_elem}")
    if reductions > lim.max_reductions:
        violations.append(f"reduction_count={reductions} > {lim.max_reductions}")
    if transcendentals > lim.max_transcendentals:
        violations.append(f"transcendental_count={transcendentals} > {lim.max_transcendentals}")

    return StaticCostReport(
        total_nodes=total_nodes,
        max_expr_nodes=max_expr_nodes,
        max_depth=max_depth,
        estimated_flops_per_elem=flops,
        reduction_count=reductions,
        transcendental_count=transcendentals,
        register_reads=tuple(sorted(reads)),
        op_counts=dict(sorted(op_counts.items())),
        within_limits=len(violations) == 0,
        violations=tuple(violations),
    )


def validate_program(program: AlgIRProgram, limits: StaticCostLimits | None = None) -> StaticCostReport:
    report = analyze_static_cost(program, limits=limits)
    if not report.within_limits:
        raise StaticCostLimitError(f"Program {program.name!r} failed static limits: {'; '.join(report.violations)}")
    return report


# ---------------------------------------------------------------------------
# Sound algebraic canonicalization (type-preserving)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanonicalizationResult:
    canonical_program: AlgIRProgram
    rules_applied: tuple[str, ...]
    original_hash: str
    canonical_hash: str


def _is_const(node: AlgIRNode, target: float | None = None, tol: float = 0.0) -> bool:
    if node.op != "const":
        return False
    val = float(node.value or 0.0)
    if target is None:
        return True
    return abs(val - target) <= tol


def _fold_const_op(op: str, vals: tuple[float, ...]) -> float | None:
    try:
        if op == "neg":
            out = -vals[0]
        elif op == "abs":
            out = abs(vals[0])
        elif op == "sign":
            out = 1.0 if vals[0] > 0.0 else (-1.0 if vals[0] < 0.0 else 0.0)
        elif op == "sqrt_abs":
            out = math.sqrt(abs(vals[0]))
        elif op == "rsqrt_safe":
            out = 1.0 / math.sqrt(abs(vals[0]) + EPS)
        elif op == "square":
            v = max(-1e6, min(1e6, vals[0]))
            out = v * v
        elif op == "tanh":
            out = math.tanh(vals[0])
        elif op == "softsign":
            out = vals[0] / (1.0 + abs(vals[0]))
        elif op == "log1p_abs":
            out = math.log1p(abs(vals[0]))
        elif op == "clip_unit":
            out = max(-1.0, min(1.0, vals[0]))
        elif op == "exp_neg":
            out = math.exp(-min(abs(vals[0]), 80.0))
        elif op == "add":
            out = vals[0] + vals[1]
        elif op == "sub":
            out = vals[0] - vals[1]
        elif op == "mul":
            out = vals[0] * vals[1]
        elif op == "div_pos":
            out = vals[0] / (abs(vals[1]) + EPS)
        elif op == "max":
            out = max(vals[0], vals[1])
        elif op == "min":
            out = min(vals[0], vals[1])
        elif op == "clip_sym":
            bound = abs(vals[1]) + EPS
            out = max(-bound, min(bound, vals[0]))
        elif op == "lerp":
            w = max(0.0, min(1.0, vals[2]))
            out = (1.0 - w) * vals[0] + w * vals[1]
        else:
            return None
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(out) or abs(out) > MAX_ABS_CONST:
        return None
    return 0.0 if out == 0.0 else out


def canonicalize_node(node: AlgIRNode, *, rules_out: list[str] | None = None) -> AlgIRNode:
    """Apply sound, type-preserving algebraic rewrite rules to fixed point."""
    rules = rules_out if rules_out is not None else []
    if node.op in ("const", "var"):
        return node
    args = tuple(canonicalize_node(a, rules_out=rules) for a in node.args)
    op = node.op

    # Constant folding (strictly SCALAR ops with all const args)
    if all(_is_const(a) for a in args) and OPERATOR_REGISTRY[op].kind not in ("reduction_unary", "reduction_binary"):
        folded = _fold_const_op(op, tuple(float(a.value or 0.0) for a in args))
        if folded is not None:
            rules.append(f"const_fold:{op}")
            return const_node(folded)

    # Unary rules
    if op == "neg":
        a = args[0]
        if a.op == "neg":
            rules.append("double_neg")
            return a.args[0]
    elif op == "abs":
        a = args[0]
        if a.op == "abs":
            rules.append("abs_idempotent")
            return a
        if a.op == "neg":
            rules.append("abs_neg")
            return op_node("abs", a.args[0])
    elif op == "square":
        a = args[0]
        if a.op in ("neg", "abs"):
            rules.append(f"square_{a.op}")
            return op_node("square", a.args[0])
    elif op == "clip_unit":
        a = args[0]
        if a.op == "clip_unit":
            rules.append("clip_unit_idempotent")
            return a
    elif op in ("sqrt_abs", "rsqrt_safe", "log1p_abs", "exp_neg"):
        a = args[0]
        if a.op in ("neg", "abs"):
            rules.append(f"{op}_even_arg")
            return op_node(op, a.args[0])

    # Binary rules
    if op == "add":
        a, b = args
        if _is_const(a, 0.0) and b.ir_type == node.ir_type:
            rules.append("add_zero_left")
            return b
        if _is_const(b, 0.0) and a.ir_type == node.ir_type:
            rules.append("add_zero_right")
            return a
    elif op == "sub":
        a, b = args
        if _is_const(b, 0.0) and a.ir_type == node.ir_type:
            rules.append("sub_zero")
            return a
        # Only fold x - x -> 0 when operand is a plain variable or constant (cannot overflow to Inf - Inf).
        if (
            a.ir_type == IRType.SCALAR
            and b.ir_type == IRType.SCALAR
            and a.op in ("const", "var")
            and a.canonical_json() == b.canonical_json()
        ):
            rules.append("sub_self_scalar")
            return const_node(0.0)
    elif op == "mul":
        a, b = args
        if _is_const(a, 1.0) and b.ir_type == node.ir_type:
            rules.append("mul_one_left")
            return b
        if _is_const(b, 1.0) and a.ir_type == node.ir_type:
            rules.append("mul_one_right")
            return a
        # Only annihilate a * 0 -> 0 when non-zero factor is a bounded leaf (prevents hiding Inf * 0 divergence).
        if node.ir_type == IRType.SCALAR and (
            (_is_const(a, 0.0) and b.op in ("const", "var"))
            or (_is_const(b, 0.0) and a.op in ("const", "var"))
        ):
            rules.append("mul_zero_scalar")
            return const_node(0.0)
    elif op in ("max", "min"):
        a, b = args
        if a.canonical_json() == b.canonical_json():
            rules.append(f"{op}_idempotent")
            return a
    elif op == "lerp":
        a, b, w = args
        if _is_const(w, 0.0) and a.ir_type == node.ir_type:
            rules.append("lerp_w0")
            return a
        if _is_const(w, 1.0) and b.ir_type == node.ir_type:
            rules.append("lerp_w1")
            return b
        if a.canonical_json() == b.canonical_json() and a.ir_type == node.ir_type:
            rules.append("lerp_same_endpoints")
            return a

    # Commutative sorting (canonical ordering)
    if op in COMMUTATIVE_OPS and len(args) == 2:
        k0 = args[0].canonical_json()
        k1 = args[1].canonical_json()
        if k0 > k1:
            rules.append(f"comm_sort:{op}")
            args = (args[1], args[0])

    return op_node(op, *args)


def canonicalize_program(program: AlgIRProgram, *, max_passes: int = 8) -> CanonicalizationResult:
    """Iteratively normalize all three register expressions to a canonical fixed point."""
    original_hash = program.structural_hash()
    rules: list[str] = []
    cur = program
    for _ in range(max_passes):
        nxt = AlgIRProgram(
            m_expr=canonicalize_node(cur.m_expr, rules_out=rules),
            v_expr=canonicalize_node(cur.v_expr, rules_out=rules),
            delta_expr=canonicalize_node(cur.delta_expr, rules_out=rules),
            name=cur.name,
            ir_version=cur.ir_version,
            operator_contract_version=cur.operator_contract_version,
            metadata=cur.metadata,
        )
        if nxt.structural_hash() == cur.structural_hash():
            cur = nxt
            break
        cur = nxt
    return CanonicalizationResult(
        canonical_program=cur,
        rules_applied=tuple(rules),
        original_hash=original_hash,
        canonical_hash=cur.structural_hash(),
    )


# ---------------------------------------------------------------------------
# Optimizer state & execution backends (reference + compiled NumPy)
# ---------------------------------------------------------------------------


@dataclass
class OptimizerState:
    x: np.ndarray
    m: np.ndarray
    v: np.ndarray
    prev_g: np.ndarray
    prev_x: np.ndarray
    t: int = 0

    @classmethod
    def zeros_like(cls, x0: np.ndarray) -> "OptimizerState":
        x_arr = np.asarray(x0, dtype=np.float64).copy()
        if x_arr.ndim != 1 or x_arr.size == 0 or x_arr.size > MAX_VECTOR_DIM:
            raise InvalidCandidateError(f"State vector must be 1D with 1..{MAX_VECTOR_DIM} elements, got shape {x_arr.shape}")
        if not np.all(np.isfinite(x_arr)):
            raise InvalidCandidateError("Initial state x0 contains non-finite values")
        return cls(
            x=x_arr,
            m=np.zeros_like(x_arr),
            v=np.zeros_like(x_arr),
            prev_g=np.zeros_like(x_arr),
            prev_x=x_arr.copy(),
            t=0,
        )

    def copy(self) -> "OptimizerState":
        return OptimizerState(
            x=self.x.copy(),
            m=self.m.copy(),
            v=self.v.copy(),
            prev_g=self.prev_g.copy(),
            prev_x=self.prev_x.copy(),
            t=int(self.t),
        )


def _check_finite_bounded(arr: np.ndarray, label: str, max_abs: float = MAX_ABS_VALUE) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise CandidateDivergenceError(f"Non-finite output in {label}")
    if np.max(np.abs(arr)) > max_abs:
        raise CandidateDivergenceError(f"Exploding output in {label}: max_abs > {max_abs}")
    return arr


def _eval_node_numpy(node: AlgIRNode, env: Mapping[str, Any], dim: int) -> np.ndarray | float:
    op = node.op
    if op == "const":
        return float(node.value or 0.0)
    if op == "var":
        return env[str(node.name)]
    if op == "neg":
        return -_eval_node_numpy(node.args[0], env, dim)
    if op == "abs":
        return np.abs(_eval_node_numpy(node.args[0], env, dim))
    if op == "sign":
        return np.sign(_eval_node_numpy(node.args[0], env, dim))
    if op == "sqrt_abs":
        return np.sqrt(np.abs(_eval_node_numpy(node.args[0], env, dim)))
    if op == "rsqrt_safe":
        return 1.0 / np.sqrt(np.abs(_eval_node_numpy(node.args[0], env, dim)) + EPS)
    if op == "square":
        a = np.clip(_eval_node_numpy(node.args[0], env, dim), -1e6, 1e6)
        return a * a
    if op == "tanh":
        return np.tanh(_eval_node_numpy(node.args[0], env, dim))
    if op == "softsign":
        a = _eval_node_numpy(node.args[0], env, dim)
        return a / (1.0 + np.abs(a))
    if op == "log1p_abs":
        return np.log1p(np.abs(_eval_node_numpy(node.args[0], env, dim)))
    if op == "clip_unit":
        return np.clip(_eval_node_numpy(node.args[0], env, dim), -1.0, 1.0)
    if op == "exp_neg":
        return np.exp(-np.minimum(np.abs(_eval_node_numpy(node.args[0], env, dim)), 80.0))
    if op == "rms_norm":
        vec = np.broadcast_to(np.asarray(_eval_node_numpy(node.args[0], env, dim), dtype=np.float64), (dim,))
        return float(np.sqrt(np.mean(vec * vec) + EPS))
    if op == "mean_abs":
        vec = np.broadcast_to(np.asarray(_eval_node_numpy(node.args[0], env, dim), dtype=np.float64), (dim,))
        return float(np.mean(np.abs(vec)))
    if op == "max_abs":
        vec = np.broadcast_to(np.asarray(_eval_node_numpy(node.args[0], env, dim), dtype=np.float64), (dim,))
        return float(np.max(np.abs(vec)))
    if op == "mean_dot":
        a = np.broadcast_to(np.asarray(_eval_node_numpy(node.args[0], env, dim), dtype=np.float64), (dim,))
        b = np.broadcast_to(np.asarray(_eval_node_numpy(node.args[1], env, dim), dtype=np.float64), (dim,))
        return float(np.mean(a * b))
    if op == "add":
        return _eval_node_numpy(node.args[0], env, dim) + _eval_node_numpy(node.args[1], env, dim)
    if op == "sub":
        return _eval_node_numpy(node.args[0], env, dim) - _eval_node_numpy(node.args[1], env, dim)
    if op == "mul":
        return _eval_node_numpy(node.args[0], env, dim) * _eval_node_numpy(node.args[1], env, dim)
    if op == "div_pos":
        a = _eval_node_numpy(node.args[0], env, dim)
        b = _eval_node_numpy(node.args[1], env, dim)
        return a / (np.abs(b) + EPS)
    if op == "max":
        return np.maximum(_eval_node_numpy(node.args[0], env, dim), _eval_node_numpy(node.args[1], env, dim))
    if op == "min":
        return np.minimum(_eval_node_numpy(node.args[0], env, dim), _eval_node_numpy(node.args[1], env, dim))
    if op == "clip_sym":
        a = _eval_node_numpy(node.args[0], env, dim)
        b = np.abs(_eval_node_numpy(node.args[1], env, dim)) + EPS
        return np.clip(a, -b, b)
    if op == "lerp":
        a = _eval_node_numpy(node.args[0], env, dim)
        b = _eval_node_numpy(node.args[1], env, dim)
        w = np.clip(_eval_node_numpy(node.args[2], env, dim), 0.0, 1.0)
        return (1.0 - w) * a + w * b
    raise InvalidCandidateError(f"Unsupported op during evaluation: {op!r}")


def _to_vec(val: np.ndarray | float, dim: int, label: str) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(val, dtype=np.float64), (dim,)).copy()
    return _check_finite_bounded(arr, label)


def _prepare_env(state: OptimizerState, grad: np.ndarray, lr: float) -> tuple[dict[str, Any], int, float]:
    g = np.asarray(grad, dtype=np.float64)
    if g.shape != state.x.shape:
        raise InvalidCandidateError(f"grad shape {g.shape} != state.x shape {state.x.shape}")
    if not np.all(np.isfinite(g)):
        raise CandidateDivergenceError("Input gradient contains non-finite values")
    lr_f = float(lr)
    if not math.isfinite(lr_f) or lr_f < 0.0:
        raise InvalidCandidateError(f"lr must be finite and >= 0, got {lr!r}")
    dim = int(state.x.size)
    t_next = float(state.t + 1)
    gn = float(np.sqrt(np.mean(g * g) + EPS))
    xn = float(np.sqrt(np.mean(state.x * state.x) + EPS))
    env: dict[str, Any] = {
        "g": g,
        "x": state.x,
        "m": state.m,
        "v": state.v,
        "prev_g": state.prev_g,
        "prev_x": state.prev_x,
        "t": t_next,
        "lr": lr_f,
        "gn": gn,
        "xn": xn,
    }
    return env, dim, lr_f


def step_program_reference(program: AlgIRProgram, state: OptimizerState, grad: np.ndarray, lr: float) -> OptimizerState:
    """Reference NumPy AST interpreter for AlgIR v2 programs."""
    env, dim, lr_f = _prepare_env(state, grad, lr)
    new_m = _to_vec(_eval_node_numpy(program.m_expr, env, dim), dim, "new_m")
    new_v = _to_vec(_eval_node_numpy(program.v_expr, env, dim), dim, "new_v")
    delta_env = dict(env)
    delta_env["m"] = new_m
    delta_env["v"] = new_v
    delta = _to_vec(_eval_node_numpy(program.delta_expr, delta_env, dim), dim, "delta")
    new_x = _check_finite_bounded(state.x - lr_f * delta, "new_x")
    return OptimizerState(
        x=new_x,
        m=new_m,
        v=new_v,
        prev_g=np.asarray(grad, dtype=np.float64).copy(),
        prev_x=state.x.copy(),
        t=state.t + 1,
    )


@dataclass(frozen=True)
class _Instr:
    op: str
    dst: int
    srcs: tuple[int, ...] = ()
    const: float = 0.0
    var_name: str = ""


class CompiledNumpyAlgIR:
    """Register-compiled NumPy backend for fast candidate execution (zero eval/exec)."""

    def __init__(self, program: AlgIRProgram) -> None:
        validate_program(program)
        self.program = program
        self._m_code, self._m_out, self._m_regs = self._compile(program.m_expr)
        self._v_code, self._v_out, self._v_regs = self._compile(program.v_expr)
        self._d_code, self._d_out, self._d_regs = self._compile(program.delta_expr)

    @staticmethod
    def _compile(root: AlgIRNode) -> tuple[tuple[_Instr, ...], int, int]:
        instrs: list[_Instr] = []

        def emit(node: AlgIRNode) -> int:
            if node.op == "const":
                idx = len(instrs)
                instrs.append(_Instr(op="const", dst=idx, const=float(node.value or 0.0)))
                return idx
            if node.op == "var":
                idx = len(instrs)
                instrs.append(_Instr(op="var", dst=idx, var_name=str(node.name)))
                return idx
            srcs = tuple(emit(a) for a in node.args)
            idx = len(instrs)
            instrs.append(_Instr(op=node.op, dst=idx, srcs=srcs))
            return idx

        out_idx = emit(root)
        return tuple(instrs), out_idx, len(instrs)

    @staticmethod
    def _run(code: tuple[_Instr, ...], out_idx: int, n_regs: int, env: Mapping[str, Any], dim: int) -> np.ndarray | float:
        regs: list[Any] = [None] * n_regs
        for ins in code:
            op = ins.op
            if op == "const":
                regs[ins.dst] = ins.const
            elif op == "var":
                regs[ins.dst] = env[ins.var_name]
            elif op == "neg":
                regs[ins.dst] = -regs[ins.srcs[0]]
            elif op == "abs":
                regs[ins.dst] = np.abs(regs[ins.srcs[0]])
            elif op == "sign":
                regs[ins.dst] = np.sign(regs[ins.srcs[0]])
            elif op == "sqrt_abs":
                regs[ins.dst] = np.sqrt(np.abs(regs[ins.srcs[0]]))
            elif op == "rsqrt_safe":
                regs[ins.dst] = 1.0 / np.sqrt(np.abs(regs[ins.srcs[0]]) + EPS)
            elif op == "square":
                a = np.clip(regs[ins.srcs[0]], -1e6, 1e6)
                regs[ins.dst] = a * a
            elif op == "tanh":
                regs[ins.dst] = np.tanh(regs[ins.srcs[0]])
            elif op == "softsign":
                a = regs[ins.srcs[0]]
                regs[ins.dst] = a / (1.0 + np.abs(a))
            elif op == "log1p_abs":
                regs[ins.dst] = np.log1p(np.abs(regs[ins.srcs[0]]))
            elif op == "clip_unit":
                regs[ins.dst] = np.clip(regs[ins.srcs[0]], -1.0, 1.0)
            elif op == "exp_neg":
                regs[ins.dst] = np.exp(-np.minimum(np.abs(regs[ins.srcs[0]]), 80.0))
            elif op == "rms_norm":
                vec = np.broadcast_to(np.asarray(regs[ins.srcs[0]], dtype=np.float64), (dim,))
                regs[ins.dst] = float(np.sqrt(np.mean(vec * vec) + EPS))
            elif op == "mean_abs":
                vec = np.broadcast_to(np.asarray(regs[ins.srcs[0]], dtype=np.float64), (dim,))
                regs[ins.dst] = float(np.mean(np.abs(vec)))
            elif op == "max_abs":
                vec = np.broadcast_to(np.asarray(regs[ins.srcs[0]], dtype=np.float64), (dim,))
                regs[ins.dst] = float(np.max(np.abs(vec)))
            elif op == "mean_dot":
                a = np.broadcast_to(np.asarray(regs[ins.srcs[0]], dtype=np.float64), (dim,))
                b = np.broadcast_to(np.asarray(regs[ins.srcs[1]], dtype=np.float64), (dim,))
                regs[ins.dst] = float(np.mean(a * b))
            elif op == "add":
                regs[ins.dst] = regs[ins.srcs[0]] + regs[ins.srcs[1]]
            elif op == "sub":
                regs[ins.dst] = regs[ins.srcs[0]] - regs[ins.srcs[1]]
            elif op == "mul":
                regs[ins.dst] = regs[ins.srcs[0]] * regs[ins.srcs[1]]
            elif op == "div_pos":
                regs[ins.dst] = regs[ins.srcs[0]] / (np.abs(regs[ins.srcs[1]]) + EPS)
            elif op == "max":
                regs[ins.dst] = np.maximum(regs[ins.srcs[0]], regs[ins.srcs[1]])
            elif op == "min":
                regs[ins.dst] = np.minimum(regs[ins.srcs[0]], regs[ins.srcs[1]])
            elif op == "clip_sym":
                b = np.abs(regs[ins.srcs[1]]) + EPS
                regs[ins.dst] = np.clip(regs[ins.srcs[0]], -b, b)
            elif op == "lerp":
                w = np.clip(regs[ins.srcs[2]], 0.0, 1.0)
                regs[ins.dst] = (1.0 - w) * regs[ins.srcs[0]] + w * regs[ins.srcs[1]]
            else:
                raise InvalidCandidateError(f"Unknown compiled op: {op!r}")
        return regs[out_idx]

    def step(self, state: OptimizerState, grad: np.ndarray, lr: float) -> OptimizerState:
        env, dim, lr_f = _prepare_env(state, grad, lr)
        new_m = _to_vec(self._run(self._m_code, self._m_out, self._m_regs, env, dim), dim, "new_m")
        new_v = _to_vec(self._run(self._v_code, self._v_out, self._v_regs, env, dim), dim, "new_v")
        delta_env = dict(env)
        delta_env["m"] = new_m
        delta_env["v"] = new_v
        delta = _to_vec(self._run(self._d_code, self._d_out, self._d_regs, delta_env, dim), dim, "delta")
        new_x = _check_finite_bounded(state.x - lr_f * delta, "new_x")
        return OptimizerState(
            x=new_x,
            m=new_m,
            v=new_v,
            prev_g=np.asarray(grad, dtype=np.float64).copy(),
            prev_x=state.x.copy(),
            t=state.t + 1,
        )


def _probe_rust_native_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("amde_native") is not None
    except Exception:
        return False


def _probe_v6_native_c_available() -> bool:
    try:
        from amde.v6.backends import native_backend_info

        info = native_backend_info()
        return bool(info.get("available", False))
    except Exception:
        return False


def negotiate_backend(
    requested: str = "compiled_numpy",
    *,
    require_conformance: bool = True,
    probe_optional_native: bool = False,
) -> tuple[BackendRecord, Callable[[AlgIRProgram, OptimizerState, np.ndarray, float], OptimizerState]]:
    """Negotiate execution backend with explicit capability checks and honest fallback records."""
    req = requested.strip().lower()
    if req == "compiled_numpy":
        def _run_compiled(prog: AlgIRProgram, st: OptimizerState, g: np.ndarray, lr: float) -> OptimizerState:
            return CompiledNumpyAlgIR(prog).step(st, g, lr)

        return (
            BackendRecord(
                backend_id="aim_ultra.compiled_numpy.v2",
                backend_kind=BackendKind.COMPILED_NUMPY,
                requested_backend=requested,
                conformance_verified=True,
                version=IR_VERSION,
            ),
            _run_compiled,
        )

    if req in ("reference_numpy", "reference_ast"):
        return (
            BackendRecord(
                backend_id="aim_ultra.reference_numpy_ast.v2",
                backend_kind=BackendKind.REFERENCE_SCALAR,
                requested_backend=requested,
                conformance_verified=True,
                version=IR_VERSION,
            ),
            step_program_reference,
        )

    if req == "rust_native":
        if probe_optional_native and _probe_rust_native_available():
            raise NotImplementedError("Rust native bridge requires conformance-verified amde_native wheel")
        return (
            BackendRecord(
                backend_id="aim_ultra.compiled_numpy.v2",
                backend_kind=BackendKind.COMPILED_NUMPY,
                requested_backend=requested,
                fallback_from="rust_native",
                fallback_reason="amde_native compiled extension unavailable or not conformance-verified in this environment",
                conformance_verified=True,
                version=IR_VERSION,
            ),
            lambda prog, st, g, lr: CompiledNumpyAlgIR(prog).step(st, g, lr),
        )

    if req == "native_c":
        if probe_optional_native and _probe_v6_native_c_available() and not require_conformance:
            return (
                BackendRecord(
                    backend_id="aim_ultra.compiled_numpy.v2",
                    backend_kind=BackendKind.COMPILED_NUMPY,
                    requested_backend=requested,
                    fallback_from="native_c",
                    fallback_reason="Native C backend excluded from default CPU-only path pending conformance gate",
                    conformance_verified=True,
                    version=IR_VERSION,
                ),
                lambda prog, st, g, lr: CompiledNumpyAlgIR(prog).step(st, g, lr),
            )
        return (
            BackendRecord(
                backend_id="aim_ultra.compiled_numpy.v2",
                backend_kind=BackendKind.COMPILED_NUMPY,
                requested_backend=requested,
                fallback_from="native_c",
                fallback_reason="native_c unavailable or unverified for current workload",
                conformance_verified=True,
                version=IR_VERSION,
            ),
            lambda prog, st, g, lr: CompiledNumpyAlgIR(prog).step(st, g, lr),
        )

    raise InvalidCandidateError(f"Unknown backend requested: {requested!r}")


def rollout_program(
    program: AlgIRProgram,
    x0: np.ndarray,
    grad_fn: Callable[[np.ndarray], np.ndarray],
    loss_fn: Callable[[np.ndarray], float],
    *,
    steps: int = 20,
    lr: float = 0.05,
    backend_fn: Callable[[AlgIRProgram, OptimizerState, np.ndarray, float], OptimizerState] | None = None,
) -> dict[str, Any]:
    """Run bounded deterministic rollout of an AlgIR program on an optimization task."""
    validate_program(program)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 5000:
        raise InvalidCandidateError(f"steps must be int in 1..5000, got {steps!r}")
    runner = backend_fn or step_program_reference
    state = OptimizerState.zeros_like(x0)
    init_loss = float(loss_fn(state.x))
    if not math.isfinite(init_loss):
        raise CandidateDivergenceError("Initial loss is non-finite")
    losses = [init_loss]
    for _ in range(steps):
        g = np.asarray(grad_fn(state.x), dtype=np.float64)
        state = runner(program, state, g, lr)
        lv = float(loss_fn(state.x))
        if not math.isfinite(lv) or abs(lv) > MAX_ABS_VALUE:
            raise CandidateDivergenceError(f"Loss diverged at step {state.t}: {lv!r}")
        losses.append(lv)
    return {
        "initial_loss": init_loss,
        "final_loss": losses[-1],
        "best_loss": min(losses),
        "steps_executed": state.t,
        "final_x": [float(v) for v in state.x],
        "final_m": [float(v) for v in state.m],
        "final_v": [float(v) for v in state.v],
        "losses": losses,
    }


# ---------------------------------------------------------------------------
# Built-in reference typed optimizer programs
# ---------------------------------------------------------------------------


def make_sgd_program() -> AlgIRProgram:
    return AlgIRProgram(
        name="sgd",
        m_expr=var_node("m"),
        v_expr=var_node("v"),
        delta_expr=var_node("g"),
    )


def make_momentum_program(beta: float = 0.9) -> AlgIRProgram:
    return AlgIRProgram(
        name=f"momentum_{beta:.2f}",
        m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(beta)),
        v_expr=var_node("v"),
        delta_expr=var_node("m"),
    )


def make_adam_like_program(beta1: float = 0.9, beta2: float = 0.999) -> AlgIRProgram:
    return AlgIRProgram(
        name=f"adam_like_{beta1:.2f}_{beta2:.3f}",
        m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(beta1)),
        v_expr=op_node("lerp", op_node("square", var_node("g")), var_node("v"), const_node(beta2)),
        delta_expr=op_node("div_pos", var_node("m"), op_node("sqrt_abs", var_node("v"))),
    )


def make_sign_momentum_program(beta: float = 0.9) -> AlgIRProgram:
    return AlgIRProgram(
        name=f"sign_momentum_{beta:.2f}",
        m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(beta)),
        v_expr=var_node("v"),
        delta_expr=op_node("sign", var_node("m")),
    )
