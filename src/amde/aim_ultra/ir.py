"""Typed, bounded, data-only AlgIR v2 DSL, static cost checker, canonicalizer, and backends.

Strictly zero eval/exec/arbitrary imports and zero eager torch/sklearn/lightgbm imports.
Wire-compatible with AMDE v6 AlgIR for scalar-weight lerp and standard ops; vector-weight lerp is an AIM ULTRA v2 extension.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import functools
import importlib
import importlib.util
import json
import logging
import math
import os
import sys
import threading
from typing import Any, Callable, Iterator, Mapping, Sequence

_logger = logging.getLogger(__name__)

import numpy as np

from .contracts import (
    BackendKind,
    BackendRecord,
    CandidateDivergenceError,
    CanonicalRecord,
    InvalidCandidateError,
    ResourceBudget,
    SCHEMA_VERSION,
    StaticCostLimitError,
    StaticCostReport,
    require_int_not_bool,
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


@functools.lru_cache(maxsize=512)
def _check_triad_native_compat(m_expr: AlgIRNode, v_expr: AlgIRNode, delta_expr: AlgIRNode) -> tuple[bool, str | None]:
    def _walk(node: AlgIRNode) -> str | None:
        if node.op in ("const", "var"):
            return None
        if node.op not in OPERATOR_REGISTRY:
            return f"unsupported operator {node.op!r} for native v6 bridge"
        if node.op == "lerp":
            if len(node.args) != 3 or node.args[2].ir_type != IRType.SCALAR:
                return "vector-weight lerp is an AIM ULTRA v2 extension unsupported by v6/rust_native/native_c"
        for child in node.args:
            err = _walk(child)
            if err is not None:
                return err
        return None

    for expr in (m_expr, v_expr, delta_expr):
        err = _walk(expr)
        if err is not None:
            return False, err
    return True, None


def check_native_program_compatibility(program: AlgIRProgram) -> tuple[bool, str | None]:
    """Check whether an AlgIR v2 program is compatible with v6/C99/Rust native backends.

    AMDE v6, ISO C99 `_algir_core`, and Rust `amde_algir`/`amde_egraph` require scalar-weight
    `lerp` (3rd arg `IRType.SCALAR`) and standard bounded AST limits. Vector-weight `lerp` is an
    AIM ULTRA v2 extension that cleanly falls back to `CompiledNumpyAlgIR`.
    """
    if program.ir_version != IR_VERSION or program.operator_contract_version != OPERATOR_CONTRACT_VERSION:
        return False, f"unsupported IR/contract version ({program.ir_version}, {program.operator_contract_version})"

    ok, err = _check_triad_native_compat(program.m_expr, program.v_expr, program.delta_expr)
    if not ok:
        return False, err

    cost = analyze_static_cost(program)
    if not cost.within_limits:
        return False, f"static limits exceeded: {'; '.join(cost.violations)}"
    return True, None


_NATIVE_EGRAPH_SOUNDNESS_LOCK = threading.Lock()
_NATIVE_EGRAPH_SOUNDNESS_CACHE: dict[tuple[int, bool], tuple[Any, bool]] = {}


def _native_egraph_is_sound(native_mod: Any, *, require_batch: bool = False) -> bool:
    """Verify once per loaded native module that it preserves IEEE-754 soundness invariants.

    Stale prebuilt `_amde_v7_native` wheels may contain the superseded `sub(a, a) -> 0`
    or `sqrt_abs(square(a)) -> abs(a)` rewrites that turn `Inf - Inf` NaNs into `0.0`
    or drop `square`'s `[-1e6, 1e6]` clamp. Stores the module reference alongside the
    cached verdict so GC address reuse cannot return a stale result. When a module fails
    this probe, callers transparently fall back to the sound `amde.v6.egraph` path.
    """
    if native_mod is None or not hasattr(native_mod, "egraph_canonicalize_program_json"):
        return False
    if require_batch and not hasattr(native_mod, "egraph_canonicalize_batch_json"):
        return False
    cache_key = (id(native_mod), require_batch)
    with _NATIVE_EGRAPH_SOUNDNESS_LOCK:
        cached = _NATIVE_EGRAPH_SOUNDNESS_CACHE.get(cache_key)
        if cached is not None and cached[0] is native_mod:
            return cached[1]
    expected_m = {
        "op": "sub",
        "type": "scalar",
        "args": [
            {"op": "square", "type": "scalar", "args": [{"op": "var", "type": "scalar", "name": "gn"}]},
            {"op": "square", "type": "scalar", "args": [{"op": "var", "type": "scalar", "name": "gn"}]},
        ],
    }
    expected_v = {
        "op": "sqrt_abs",
        "type": "scalar",
        "args": [{"op": "square", "type": "scalar", "args": [{"op": "var", "type": "scalar", "name": "gn"}]}],
    }
    probe_prog = {
        "name": "soundness_probe",
        "m_expr": expected_m,
        "v_expr": expected_v,
        "delta_expr": {"op": "var", "type": "vec", "name": "g"},
    }
    try:
        if require_batch:
            raw_pairs = native_mod.egraph_canonicalize_batch_json(
                json.dumps([probe_prog], separators=(",", ":")), 4, 64
            )
            if not isinstance(raw_pairs, (list, tuple)) or len(raw_pairs) != 1:
                raise ValueError("unexpected batch probe output length")
            canon_str = raw_pairs[0][0]
        else:
            canon_str, _ = native_mod.egraph_canonicalize_program_json(
                json.dumps(probe_prog, separators=(",", ":")), 4, 64
            )
        canon_raw = json.loads(canon_str)
        sound = (
            isinstance(canon_raw, dict)
            and canon_raw.get("m_expr") == expected_m
            and canon_raw.get("v_expr") == expected_v
        )
    except Exception:
        sound = False
    with _NATIVE_EGRAPH_SOUNDNESS_LOCK:
        _NATIVE_EGRAPH_SOUNDNESS_CACHE[cache_key] = (native_mod, sound)
    return sound


def egraph_canonicalize_program(
    program: AlgIRProgram,
    *,
    max_iters: int = 4,
    max_eclasses: int = 512,
    prefer_native: bool = True,
) -> CanonicalizationResult:
    """Run bounded E-Graph equality saturation (Rust `amde_egraph` when available, else `amde.v6.egraph`).

    Preserves exact AlgIR v2 schema, types, and semantic equivalence. Programs using v2-only
    extensions (such as vector-weight `lerp`) skip v6/Rust E-Graph cleanly and use local
    type-preserving algebraic canonicalization.
    """
    require_int_not_bool(max_iters, "max_iters", min_value=0, max_value=64)
    require_int_not_bool(max_eclasses, "max_eclasses", min_value=1, max_value=4096)
    original_hash = program.structural_hash()
    compat, _ = check_native_program_compatibility(program)
    if not compat:
        return canonicalize_program(program, use_egraph=False)

    canon_prog: AlgIRProgram | None = None
    rule_label: str | None = None

    if prefer_native:
        native_mod = _get_rust_native_module()
        if _native_egraph_is_sound(native_mod):
            try:
                prog_json = json.dumps(program.to_v6_dict(), separators=(",", ":"))
                canon_str, _ = native_mod.egraph_canonicalize_program_json(
                    prog_json, int(max_iters), int(max_eclasses)
                )
                canon_raw = json.loads(canon_str)
                canon_prog = AlgIRProgram.from_dict(
                    {
                        "ir_version": program.ir_version,
                        "operator_contract_version": program.operator_contract_version,
                        "name": program.name,
                        "m_expr": canon_raw["m_expr"],
                        "v_expr": canon_raw["v_expr"],
                        "delta_expr": canon_raw["delta_expr"],
                        "metadata": dict(program.metadata),
                    }
                )
                rule_label = "egraph_rust"
            except Exception:
                canon_prog = None
                rule_label = None

    if canon_prog is None:
        from amde.v6.egraph import canonicalize_program as v6_egraph_canonicalize
        from amde.v6.ir import AlgIRProgram as V6AlgIRProgram

        v6_prog = V6AlgIRProgram.from_dict(program.to_v6_dict())
        canon_v6, _ = v6_egraph_canonicalize(v6_prog, max_iters=max_iters, max_eclasses=max_eclasses)
        canon_dict = canon_v6.to_dict()
        canon_prog = AlgIRProgram.from_dict(
            {
                "ir_version": program.ir_version,
                "operator_contract_version": program.operator_contract_version,
                "name": program.name,
                "m_expr": canon_dict["m_expr"],
                "v_expr": canon_dict["v_expr"],
                "delta_expr": canon_dict["delta_expr"],
                "metadata": dict(program.metadata),
            }
        )
        rule_label = "egraph_python"

    validate_program(canon_prog)
    if (
        canon_prog.m_expr.ir_type != program.m_expr.ir_type
        or canon_prog.v_expr.ir_type != program.v_expr.ir_type
        or canon_prog.delta_expr.ir_type != program.delta_expr.ir_type
    ):
        canon_prog = program
        rule_label = None

    canon_hash = canon_prog.structural_hash()
    rules = (rule_label,) if (rule_label is not None and canon_hash != original_hash) else ()
    return CanonicalizationResult(
        canonical_program=canon_prog,
        rules_applied=rules,
        original_hash=original_hash,
        canonical_hash=canon_hash,
    )


def _canonicalize_fixed_point(program: AlgIRProgram, *, max_passes: int) -> tuple[AlgIRProgram, list[str]]:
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
    return cur, rules


def canonicalize_program(
    program: AlgIRProgram,
    *,
    max_passes: int = 8,
    use_egraph: bool = True,
    egraph_max_iters: int = 4,
    egraph_max_eclasses: int = 512,
    prefer_native_egraph: bool = True,
) -> CanonicalizationResult:
    """Iteratively normalize all three register expressions to a canonical fixed point.

    Optionally applies bounded E-Graph equality saturation (Rust `amde_egraph` / Python
    `amde.v6.egraph`) for compatible programs while preserving exact AST schema and idempotence.
    """
    original_hash = program.structural_hash()
    cur, rules = _canonicalize_fixed_point(program, max_passes=max_passes)

    if use_egraph:
        compat, _ = check_native_program_compatibility(cur)
        if compat:
            eg_res = egraph_canonicalize_program(
                cur,
                max_iters=egraph_max_iters,
                max_eclasses=egraph_max_eclasses,
                prefer_native=prefer_native_egraph,
            )
            if eg_res.canonical_hash != cur.structural_hash():
                post_eg, post_rules = _canonicalize_fixed_point(eg_res.canonical_program, max_passes=max_passes)
                if post_eg.structural_hash() != cur.structural_hash() and post_eg.total_nodes() <= cur.total_nodes():
                    cur = post_eg
                    rules.extend(eg_res.rules_applied)
                    rules.extend(post_rules)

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


_NATIVE_THREAD_LOCK = threading.local()
_CONFORMANCE_TOL = 1e-12


def resolve_rayon_worker_cap(
    requested_workers: int | None = None,
    *,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
) -> int:
    """Compute bounded Rayon worker count capped by ResourceControllerV2 / ResourceBudget / os.cpu_count()."""
    cpu_cap = max(1, int(os.cpu_count() or 1))
    ctrl_cap = ResourceBudget().max_logical_threads
    if resource_controller is not None:
        prof = getattr(resource_controller, "profile", None)
        bgt = getattr(resource_controller, "budget", None)
        caps = [cpu_cap]
        if prof is not None and hasattr(prof, "max_logical_threads"):
            caps.append(int(prof.max_logical_threads))
        if bgt is not None and hasattr(bgt, "max_logical_threads"):
            caps.append(int(bgt.max_logical_threads))
        ctrl_cap = min(caps)
    elif budget is not None:
        ctrl_cap = int(budget.max_logical_threads)

    hard_cap = max(1, min(cpu_cap, ctrl_cap))
    env_raw = os.environ.get("RAYON_NUM_THREADS", "").strip()
    if env_raw:
        try:
            env_val = int(env_raw)
            if env_val >= 1:
                hard_cap = min(hard_cap, env_val)
        except ValueError:
            pass
    if requested_workers is None:
        return hard_cap
    req = require_int_not_bool(requested_workers, "workers", min_value=1)
    return min(req, hard_cap)


@contextmanager
def bounded_rayon_env(
    workers: int | None = None,
    *,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
) -> Iterator[int]:
    """Clamp both `RAYON_NUM_THREADS` and explicit `workers` inside a bounded context."""
    eff = resolve_rayon_worker_cap(
        workers,
        resource_controller=resource_controller,
        budget=budget,
    )
    prev = os.environ.get("RAYON_NUM_THREADS")
    os.environ["RAYON_NUM_THREADS"] = str(eff)
    try:
        yield eff
    finally:
        if prev is None:
            os.environ.pop("RAYON_NUM_THREADS", None)
        else:
            os.environ["RAYON_NUM_THREADS"] = prev


def get_or_create_rayon_pool(
    workers: int | None = None,
    *,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
) -> int:
    """Enforce bounded `RAYON_NUM_THREADS` and return the capped Rayon worker count."""
    eff = resolve_rayon_worker_cap(
        workers,
        resource_controller=resource_controller,
        budget=budget,
    )
    os.environ["RAYON_NUM_THREADS"] = str(eff)
    return eff


def _get_rust_native_module() -> Any | None:
    """Locate and import `_amde_v7_native` safely (never legacy `amde_native`)."""
    try:
        spec = importlib.util.find_spec("_amde_v7_native")
        mod_name = "_amde_v7_native"
        if spec is None:
            spec = importlib.util.find_spec("amde.v7._amde_v7_native")
            mod_name = "amde.v7._amde_v7_native"
        if spec is None:
            return None
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        if "_amde_v7_native" in sys.modules and sys.modules["_amde_v7_native"] is None:
            return None
        return importlib.import_module(mod_name)
    except Exception:
        return None


def _probe_rust_native_available() -> bool:
    return _get_rust_native_module() is not None


def _probe_v6_native_c_available() -> bool:
    try:
        from amde.v6.backends import native_backend_info

        info = native_backend_info()
        return bool(info.get("available", False))
    except Exception:
        return False


@functools.lru_cache(maxsize=512)
def _compile_v6_bytecode_triad(
    m_expr: AlgIRNode,
    v_expr: AlgIRNode,
    delta_expr: AlgIRNode,
) -> tuple[Any, tuple[Any, ...]]:
    from amde.v6.backends import compile_program as v6_compile_program
    from amde.v6.ir import AlgIRProgram as V6AlgIRProgram

    v6_prog = V6AlgIRProgram.from_dict(
        {
            "name": "compiled",
            "m_expr": m_expr.to_dict(),
            "v_expr": v_expr.to_dict(),
            "delta_expr": delta_expr.to_dict(),
        }
    )
    comp = v6_compile_program(v6_prog)
    tup = (
        comp.code_bytes,
        comp.n_m,
        comp.n_v,
        comp.n_d,
        comp.m_reg,
        comp.v_reg,
        comp.d_reg,
        comp.m_is_vec,
        comp.v_is_vec,
        comp.d_is_vec,
        comp.n_regs,
    )
    return comp, tup


def _compile_v6_bytecode(program: AlgIRProgram) -> tuple[Any, tuple[Any, ...]]:
    return _compile_v6_bytecode_triad(program.m_expr, program.v_expr, program.delta_expr)


def _get_thread_native_executor(
    native_mod: Any,
    triad_key: tuple[AlgIRNode, AlgIRNode, AlgIRNode],
    compiled_tup: tuple[Any, ...],
    dim: int,
) -> tuple[Any, Any]:
    from amde.v7.native import ZeroCopyStepBuffers

    cache: dict[tuple[int, tuple[AlgIRNode, AlgIRNode, AlgIRNode], int], tuple[Any, Any]] | None = getattr(
        _NATIVE_THREAD_LOCK, "exec_cache", None
    )
    if cache is None:
        cache = {}
        _NATIVE_THREAD_LOCK.exec_cache = cache
    key = (id(native_mod), triad_key, dim)
    entry = cache.get(key)
    if entry is None:
        if len(cache) >= 32:
            cache.clear()
        native_prog = native_mod.NativeAlgirProgram(*compiled_tup, max(1, int(dim)))
        bufs = ZeroCopyStepBuffers(dim)
        entry = (native_prog, bufs)
        cache[key] = entry
    return entry


def _step_rust_native(
    program: AlgIRProgram,
    state: OptimizerState,
    grad: np.ndarray,
    lr: float,
    *,
    use_simd: bool = True,
    on_fallback: Callable[[str], None] | None = None,
) -> OptimizerState:
    compat, compat_reason = _check_triad_native_compat(program.m_expr, program.v_expr, program.delta_expr)
    if not compat:
        if on_fallback is not None:
            on_fallback(compat_reason or "program incompatible with rust_native")
        return CompiledNumpyAlgIR(program).step(state, grad, lr)

    native_mod = _get_rust_native_module()
    if native_mod is None:
        if on_fallback is not None:
            on_fallback("_amde_v7_native unavailable")
        return CompiledNumpyAlgIR(program).step(state, grad, lr)

    g_arr = np.asarray(grad, dtype=np.float64)
    if g_arr.shape != state.x.shape:
        raise InvalidCandidateError(f"grad shape {g_arr.shape} != state.x shape {state.x.shape}")
    if not np.all(np.isfinite(g_arr)):
        raise CandidateDivergenceError("Input gradient contains non-finite values")
    lr_f = float(lr)
    if not math.isfinite(lr_f) or lr_f < 0.0:
        raise InvalidCandidateError(f"lr must be finite and >= 0, got {lr!r}")
    dim = int(state.x.size)

    g_arr = np.ascontiguousarray(g_arr, dtype=np.float64)
    x_arr = np.ascontiguousarray(state.x, dtype=np.float64)
    m_arr = np.ascontiguousarray(state.m, dtype=np.float64)
    v_arr = np.ascontiguousarray(state.v, dtype=np.float64)
    pg_arr = np.ascontiguousarray(state.prev_g, dtype=np.float64)
    px_arr = np.ascontiguousarray(state.prev_x, dtype=np.float64)

    _, compiled_tup = _compile_v6_bytecode_triad(program.m_expr, program.v_expr, program.delta_expr)
    t_val = float(state.t + 1)

    try:
        if hasattr(native_mod, "NativeAlgirProgram"):
            native_prog, bufs = _get_thread_native_executor(
                native_mod,
                (program.m_expr, program.v_expr, program.delta_expr),
                compiled_tup,
                dim,
            )
            np.copyto(bufs.g, g_arr)
            np.copyto(bufs.x, x_arr)
            np.copyto(bufs.m, m_arr)
            np.copyto(bufs.v, v_arr)
            np.copyto(bufs.pg, pg_arr)
            np.copyto(bufs.px, px_arr)
            native_prog.step_bytearray_into(
                bufs.g_ba,
                bufs.x_ba,
                bufs.m_ba,
                bufs.v_ba,
                bufs.pg_ba,
                bufs.px_ba,
                bufs.ox_ba,
                bufs.om_ba,
                bufs.ov_ba,
                bufs.od_ba,
                t_val,
                lr_f,
                bool(use_simd),
                None,
            )
            new_x = bufs.ox.copy()
            new_m = bufs.om.copy()
            new_v = bufs.ov.copy()
        elif hasattr(native_mod, "algir_step_raw"):
            oxb, omb, ovb, odb = native_mod.algir_step_raw(
                *compiled_tup,
                g_arr.tobytes(),
                x_arr.tobytes(),
                m_arr.tobytes(),
                v_arr.tobytes(),
                pg_arr.tobytes(),
                px_arr.tobytes(),
                t_val,
                lr_f,
                bool(use_simd),
            )
            new_x = _check_finite_bounded(np.frombuffer(oxb, dtype=np.float64).copy(), "new_x")
            new_m = _check_finite_bounded(np.frombuffer(omb, dtype=np.float64).copy(), "new_m")
            new_v = _check_finite_bounded(np.frombuffer(ovb, dtype=np.float64).copy(), "new_v")
            _check_finite_bounded(np.frombuffer(odb, dtype=np.float64), "delta")
        else:
            return CompiledNumpyAlgIR(program).step(state, grad, lr)
    except ValueError as exc:
        msg = str(exc)
        low = msg.lower()
        if "divergence" in low or "non-finite" in low or "overflow" in low:
            # Rust amde_algir enforces MAX_ABS_VALUE=1e12 on every intermediate instruction,
            # whereas AlgIR v2 checks MAX_ABS_VALUE only on final register outputs.
            # If CompiledNumpyAlgIR succeeds, only Rust's stricter intermediate clamp tripped;
            # if CompiledNumpyAlgIR also raises CandidateDivergenceError, it re-raises cleanly.
            fallback_out = CompiledNumpyAlgIR(program).step(state, grad, lr)
            if on_fallback is not None:
                on_fallback("rust_native intermediate MAX_ABS_VALUE restriction")
            return fallback_out
        raise InvalidCandidateError(msg) from exc

    return OptimizerState(
        x=new_x,
        m=new_m,
        v=new_v,
        prev_g=g_arr.copy(),
        prev_x=x_arr.copy(),
        t=state.t + 1,
    )


def _step_native_c(
    program: AlgIRProgram,
    state: OptimizerState,
    grad: np.ndarray,
    lr: float,
    *,
    on_fallback: Callable[[str], None] | None = None,
) -> OptimizerState:
    compat, compat_reason = check_native_program_compatibility(program)
    if not compat:
        if on_fallback is not None:
            on_fallback(compat_reason or "program incompatible with native_c")
        return CompiledNumpyAlgIR(program).step(state, grad, lr)

    from amde.v6.backends import step_native_c
    from amde.v6.ir import CandidateDivergenceError as V6CandidateDivergenceError, OptimizerState as V6OptimizerState

    _, _, lr_f = _prepare_env(state, grad, lr)
    g_arr = np.ascontiguousarray(grad, dtype=np.float64)
    x_arr = np.ascontiguousarray(state.x, dtype=np.float64)
    comp, _ = _compile_v6_bytecode(program)
    v6_state = V6OptimizerState(
        m=np.ascontiguousarray(state.m, dtype=np.float64),
        v=np.ascontiguousarray(state.v, dtype=np.float64),
        prev_g=np.ascontiguousarray(state.prev_g, dtype=np.float64),
        prev_x=np.ascontiguousarray(state.prev_x, dtype=np.float64),
        t=int(state.t + 1),
    )
    try:
        nx, nst, nd = step_native_c(comp, v6_state, g_arr, x_arr, lr_f)
    except V6CandidateDivergenceError:
        fallback_out = CompiledNumpyAlgIR(program).step(state, grad, lr)
        if on_fallback is not None:
            on_fallback("native_c intermediate MAX_ABS_VALUE restriction")
        return fallback_out

    new_x = _check_finite_bounded(np.asarray(nx, dtype=np.float64), "new_x")
    new_m = _check_finite_bounded(np.asarray(nst.m, dtype=np.float64), "new_m")
    new_v = _check_finite_bounded(np.asarray(nst.v, dtype=np.float64), "new_v")
    _check_finite_bounded(np.asarray(nd, dtype=np.float64), "delta")
    return OptimizerState(
        x=new_x,
        m=new_m,
        v=new_v,
        prev_g=g_arr.copy(),
        prev_x=x_arr.copy(),
        t=state.t + 1,
    )


def _verify_native_conformance(
    runner_fn: Callable[[AlgIRProgram, OptimizerState, np.ndarray, float], OptimizerState],
    program: AlgIRProgram,
    *,
    tol: float = _CONFORMANCE_TOL,
) -> tuple[bool, str | None]:
    try:
        x0 = np.array([0.5, -1.2, 0.3, -0.7, 1.4, -0.1, 0.8, -0.4], dtype=np.float64)
        g0 = np.array([0.4, -0.8, 1.1, -0.2, 0.6, -0.9, 0.3, -0.5], dtype=np.float64)
        g1 = np.array([-0.3, 0.7, -0.9, 0.5, -0.2, 0.8, -0.6, 0.4], dtype=np.float64)
        st_ref = OptimizerState.zeros_like(x0)
        st_nat = OptimizerState.zeros_like(x0)
        worst = 0.0
        for g in (g0, g1):
            st_ref = step_program_reference(program, st_ref, g, 0.05)
            st_nat = runner_fn(program, st_nat, g, 0.05)
            if st_nat.t != st_ref.t:
                return False, f"step counter mismatch: {st_nat.t} != {st_ref.t}"
            for arr_a, arr_b in ((st_ref.x, st_nat.x), (st_ref.m, st_nat.m), (st_ref.v, st_nat.v)):
                if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
                    return False, "non-finite native conformance output"
                diff = float(np.max(np.abs(arr_a - arr_b)))
                if diff > worst:
                    worst = diff
        if not math.isfinite(worst) or worst > tol:
            return False, f"native conformance mismatch: max_abs_err={worst:.3e} > {tol:.3e}"
        return True, None
    except Exception as exc:
        return False, f"native conformance error ({type(exc).__name__}): {exc}"


def canonicalize_batch_rayon(
    programs: Sequence[AlgIRProgram],
    *,
    max_iters: int = 4,
    max_eclasses: int = 512,
    workers: int = 4,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
) -> list[CanonicalizationResult]:
    """Bounded batch E-Graph canonicalization clamping `RAYON_NUM_THREADS` and `workers`."""
    require_int_not_bool(max_iters, "max_iters", min_value=0, max_value=64)
    require_int_not_bool(max_eclasses, "max_eclasses", min_value=1, max_value=4096)
    if not programs:
        return []
    with bounded_rayon_env(workers, resource_controller=resource_controller, budget=budget) as eff_workers:
        native_mod = _get_rust_native_module()
        all_compat = all(check_native_program_compatibility(p)[0] for p in programs)
        if (
            all_compat
            and _native_egraph_is_sound(native_mod, require_batch=True)
        ):
            try:
                _ = eff_workers
                progs_json = json.dumps([p.to_v6_dict() for p in programs], separators=(",", ":"))
                raw_pairs = native_mod.egraph_canonicalize_batch_json(
                    progs_json, int(max_iters), int(max_eclasses)
                )
                out: list[CanonicalizationResult] = []
                for orig_prog, (canon_str, _) in zip(programs, raw_pairs, strict=True):
                    canon_raw = json.loads(canon_str)
                    eg_prog = AlgIRProgram.from_dict(
                        {
                            "ir_version": orig_prog.ir_version,
                            "operator_contract_version": orig_prog.operator_contract_version,
                            "name": orig_prog.name,
                            "m_expr": canon_raw["m_expr"],
                            "v_expr": canon_raw["v_expr"],
                            "delta_expr": canon_raw["delta_expr"],
                            "metadata": dict(orig_prog.metadata),
                        }
                    )
                    post_cur, post_rules = _canonicalize_fixed_point(eg_prog, max_passes=8)
                    orig_fp, orig_rules = _canonicalize_fixed_point(orig_prog, max_passes=8)
                    if post_cur.structural_hash() != orig_fp.structural_hash() and post_cur.total_nodes() <= orig_fp.total_nodes():
                        rules = tuple(orig_rules) + ("egraph_rust",) + tuple(post_rules)
                        final_prog = post_cur
                    else:
                        rules = tuple(orig_rules)
                        final_prog = orig_fp
                    out.append(
                        CanonicalizationResult(
                            canonical_program=final_prog,
                            rules_applied=rules,
                            original_hash=orig_prog.structural_hash(),
                            canonical_hash=final_prog.structural_hash(),
                        )
                    )
                return out
            except Exception as exc:
                _logger.debug("Native Rust e-graph batch canonicalization failed; falling back to Python: %s", exc)
        return [
            canonicalize_program(
                p,
                use_egraph=True,
                egraph_max_iters=max_iters,
                egraph_max_eclasses=max_eclasses,
            )
            for p in programs
        ]


def evaluate_batch_rayon(
    programs: Sequence[AlgIRProgram],
    tasks: Sequence[Any],
    *,
    lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    fixed_lr: float | None = None,
    max_steps_override: int | None = None,
    workers: int = 4,
    use_simd: bool = True,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
) -> list[dict[str, Any]]:
    """Bounded batch task evaluation clamping `RAYON_NUM_THREADS` and `workers`."""
    if not programs:
        return []
    with bounded_rayon_env(workers, resource_controller=resource_controller, budget=budget) as eff_workers:
        from amde.v6.ir import AlgIRProgram as V6AlgIRProgram
        from amde.v7.native import native_eval_batch

        v6_progs = []
        for p in programs:
            compat, reason = check_native_program_compatibility(p)
            if not compat:
                raise InvalidCandidateError(reason or "Program incompatible with v6/native batch eval")
            v6_progs.append(V6AlgIRProgram.from_dict(p.to_v6_dict()))
        return native_eval_batch(
            v6_progs,
            tasks,
            lr_grid=lr_grid,
            fixed_lr=fixed_lr,
            max_steps_override=max_steps_override,
            workers=eff_workers,
            use_simd=use_simd,
        )


def screen_candidates_batch_rayon(
    programs: Sequence[Any],
    probe: Any,
    seen_egraph_hashes: set[str],
    seen_behavioral_hashes: set[str],
    *,
    check_scale_invariance: bool = True,
    max_iters: int = 4,
    max_eclasses: int = 512,
    workers: int = 4,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Bounded batch screening clamping `RAYON_NUM_THREADS` and `workers`."""
    with bounded_rayon_env(workers, resource_controller=resource_controller, budget=budget) as eff_workers:
        from amde.v6.ir import AlgIRProgram as V6AlgIRProgram
        from amde.v7.native import native_screen_candidates_batch

        v6_progs: list[Any] = []
        for p in programs:
            if isinstance(p, AlgIRProgram):
                compat, reason = check_native_program_compatibility(p)
                if not compat:
                    raise InvalidCandidateError(reason or "Program incompatible with v6/native batch screening")
                v6_progs.append(V6AlgIRProgram.from_dict(p.to_v6_dict()))
            else:
                v6_progs.append(p)
        return native_screen_candidates_batch(
            v6_progs,
            probe,
            seen_egraph_hashes,
            seen_behavioral_hashes,
            check_scale_invariance=check_scale_invariance,
            max_iters=max_iters,
            max_eclasses=max_eclasses,
            workers=eff_workers,
        )


def negotiate_backend(
    requested: str = "compiled_numpy",
    *,
    require_conformance: bool = True,
    probe_optional_native: bool = False,
    program: AlgIRProgram | None = None,
    resource_controller: Any = None,
    budget: ResourceBudget | None = None,
    use_simd: bool = True,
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
        fallback_reason: str | None = None
        if not probe_optional_native:
            fallback_reason = "optional native probe disabled (probe_optional_native=False)"
        elif program is not None and not check_native_program_compatibility(program)[0]:
            fallback_reason = check_native_program_compatibility(program)[1]
        elif not _probe_rust_native_available():
            fallback_reason = "_amde_v7_native compiled extension unavailable in this environment"

        if fallback_reason is None:
            get_or_create_rayon_pool(None, resource_controller=resource_controller, budget=budget)
            rust_fb_state: dict[str, str | None] = {"reason": None}

            def _record_rust_fb(reason: str) -> None:
                rust_fb_state["reason"] = reason

            def _run_rust(prog: AlgIRProgram, st: OptimizerState, g: np.ndarray, lr: float) -> OptimizerState:
                rust_fb_state["reason"] = None
                return _step_rust_native(prog, st, g, lr, use_simd=use_simd, on_fallback=_record_rust_fb)

            _run_rust.last_fallback_reason = lambda: rust_fb_state["reason"]  # type: ignore[attr-defined]

            conformance_ok = True
            if require_conformance:
                probe_prog = program if program is not None else make_adam_like_program()
                conformance_ok, conf_err = _verify_native_conformance(_run_rust, probe_prog)
                if not conformance_ok:
                    fallback_reason = conf_err or "rust_native conformance check failed"

            if fallback_reason is None:
                return (
                    BackendRecord(
                        backend_id="aim_ultra.rust_native.v7",
                        backend_kind=BackendKind.RUST_NATIVE,
                        requested_backend=requested,
                        conformance_verified=True,
                        version=IR_VERSION,
                    ),
                    _run_rust,
                )

        return (
            BackendRecord(
                backend_id="aim_ultra.compiled_numpy.v2",
                backend_kind=BackendKind.COMPILED_NUMPY,
                requested_backend=requested,
                fallback_from="rust_native",
                fallback_reason=fallback_reason,
                conformance_verified=True,
                version=IR_VERSION,
            ),
            lambda prog, st, g, lr: CompiledNumpyAlgIR(prog).step(st, g, lr),
        )

    if req == "native_c":
        fallback_reason = None
        if not probe_optional_native:
            fallback_reason = "optional native probe disabled (probe_optional_native=False)"
        elif program is not None and not check_native_program_compatibility(program)[0]:
            fallback_reason = check_native_program_compatibility(program)[1]
        elif not _probe_v6_native_c_available():
            fallback_reason = "native_c (_algir_native/_algir_core) unavailable in this environment"

        if fallback_reason is None:
            c_fb_state: dict[str, str | None] = {"reason": None}

            def _record_c_fb(reason: str) -> None:
                c_fb_state["reason"] = reason

            def _run_native_c(prog: AlgIRProgram, st: OptimizerState, g: np.ndarray, lr: float) -> OptimizerState:
                c_fb_state["reason"] = None
                return _step_native_c(prog, st, g, lr, on_fallback=_record_c_fb)

            _run_native_c.last_fallback_reason = lambda: c_fb_state["reason"]  # type: ignore[attr-defined]

            if require_conformance:
                probe_prog = program if program is not None else make_adam_like_program()
                conformance_ok, conf_err = _verify_native_conformance(_run_native_c, probe_prog)
                if not conformance_ok:
                    fallback_reason = conf_err or "native_c conformance check failed"

            if fallback_reason is None:
                return (
                    BackendRecord(
                        backend_id="aim_ultra.native_c.v6",
                        backend_kind=BackendKind.NATIVE_C,
                        requested_backend=requested,
                        conformance_verified=True,
                        version=IR_VERSION,
                    ),
                    _run_native_c,
                )

        return (
            BackendRecord(
                backend_id="aim_ultra.compiled_numpy.v2",
                backend_kind=BackendKind.COMPILED_NUMPY,
                requested_backend=requested,
                fallback_from="native_c",
                fallback_reason=fallback_reason,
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
