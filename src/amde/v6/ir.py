"""Typed, Stateful, Vectorized Algorithm Intermediate Representation (AlgIR) for AMDE v6.

Provides a zero-eval/exec typed expression DAG representing stateful multi-register
iterative update algorithms:

    new_m     = eval(m_expr,     env(g, x, m, v, prev_g, prev_x, t, lr, gn, xn))
    new_v     = eval(v_expr,     env(g, x, m, v, prev_g, prev_x, t, lr, gn, xn))
    delta     = eval(delta_expr, env(g, x, new_m, new_v, prev_g, prev_x, t, lr, gn, xn))
    new_x     = x - lr * delta
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Optional, Sequence

import numpy as np


EPS = 1e-8
MAX_ABS_CONST = 1e4
MAX_ABS_VALUE = 1e12
MAX_NODES_PER_EXPR = 32
MAX_TOTAL_NODES = 72
MAX_DEPTH = 9


class CandidateDivergenceError(RuntimeError):
    """Raised when a candidate AlgIR program produces non-finite or exploding updates."""


class IRValidationError(ValueError):
    """Raised when an AlgIR node or program violates typing or structural bounds."""


class IRType(str, Enum):
    VEC = "vec"
    SCALAR = "scalar"


VEC_VARS: frozenset[str] = frozenset({"g", "x", "m", "v", "prev_g", "prev_x"})
SCALAR_VARS: frozenset[str] = frozenset({"t", "lr", "gn", "xn"})
ALL_VARS: frozenset[str] = VEC_VARS | SCALAR_VARS

UNARY_ELEMENTWISE_OPS: frozenset[str] = frozenset(
    {
        "neg",
        "abs",
        "sign",
        "sqrt_abs",
        "rsqrt_safe",
        "square",
        "tanh",
        "softsign",
        "log1p_abs",
        "clip_unit",
        "exp_neg",
    }
)
REDUCTION_UNARY_OPS: frozenset[str] = frozenset({"rms_norm", "mean_abs", "max_abs"})
REDUCTION_BINARY_OPS: frozenset[str] = frozenset({"mean_dot"})
BINARY_ELEMENTWISE_OPS: frozenset[str] = frozenset(
    {"add", "sub", "mul", "div_pos", "max", "min", "clip_sym"}
)
TERNARY_OPS: frozenset[str] = frozenset({"lerp"})
COMMUTATIVE_OPS: frozenset[str] = frozenset({"add", "mul", "max", "min", "mean_dot"})
ALL_OPS: frozenset[str] = (
    UNARY_ELEMENTWISE_OPS
    | REDUCTION_UNARY_OPS
    | REDUCTION_BINARY_OPS
    | BINARY_ELEMENTWISE_OPS
    | TERNARY_OPS
)


@dataclass(frozen=True)
class IRNode:
    """Immutable typed node in an AlgIR expression tree."""

    op: str
    ir_type: IRType
    args: tuple["IRNode", ...] = ()
    value: Optional[float] = field(default=None, compare=False, hash=False)
    name: Optional[str] = None
    _value_key: Optional[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_value_key", None if self.value is None else float(self.value).hex())

    def node_count(self) -> int:
        return 1 + sum(arg.node_count() for arg in self.args)

    def depth(self) -> int:
        if not self.args:
            return 1
        return 1 + max(arg.depth() for arg in self.args)

    def to_dict(self) -> dict[str, Any]:
        if self.op == "const":
            return {"op": "const", "type": self.ir_type.value, "value": float(self.value if self.value is not None else 0.0)}
        if self.op == "var":
            return {"op": "var", "type": self.ir_type.value, "name": str(self.name)}
        return {
            "op": self.op,
            "type": self.ir_type.value,
            "args": [arg.to_dict() for arg in self.args],
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def to_pretty(self) -> str:
        if self.op == "const":
            v = float(self.value if self.value is not None else 0.0)
            return f"{v:.6g}"
        if self.op == "var":
            return str(self.name)
        arg_str = ", ".join(arg.to_pretty() for arg in self.args)
        return f"{self.op}({arg_str})"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "IRNode":
        op = raw.get("op")
        if op == "const":
            val = float(raw["value"])
            if not math.isfinite(val) or abs(val) > MAX_ABS_CONST:
                raise IRValidationError(f"Constant out of range: {val}")
            return cls(op="const", ir_type=IRType.SCALAR, value=val)
        if op == "var":
            name = str(raw["name"])
            if name in VEC_VARS:
                return cls(op="var", ir_type=IRType.VEC, name=name)
            if name in SCALAR_VARS:
                return cls(op="var", ir_type=IRType.SCALAR, name=name)
            raise IRValidationError(f"Unknown IR variable: {name!r}")
        if op not in ALL_OPS:
            raise IRValidationError(f"Unsupported IR op: {op!r}")
        raw_args = raw.get("args", ())
        args = tuple(cls.from_dict(a) for a in raw_args)
        return make_op_node(op, args)


def const_node(value: float) -> IRNode:
    val = float(value)
    if not math.isfinite(val):
        raise IRValidationError(f"Non-finite constant: {value}")
    val = max(-MAX_ABS_CONST, min(MAX_ABS_CONST, val))
    return IRNode(op="const", ir_type=IRType.SCALAR, value=val)


def var_node(name: str) -> IRNode:
    if name in VEC_VARS:
        return IRNode(op="var", ir_type=IRType.VEC, name=name)
    if name in SCALAR_VARS:
        return IRNode(op="var", ir_type=IRType.SCALAR, name=name)
    raise IRValidationError(f"Unknown IR variable: {name!r}")


def infer_op_type(op: str, arg_types: Sequence[IRType]) -> IRType:
    if op in UNARY_ELEMENTWISE_OPS:
        if len(arg_types) != 1:
            raise IRValidationError(f"{op} requires 1 argument")
        return arg_types[0]
    if op in REDUCTION_UNARY_OPS:
        if len(arg_types) != 1 or arg_types[0] != IRType.VEC:
            raise IRValidationError(f"{op} requires 1 VEC argument")
        return IRType.SCALAR
    if op in REDUCTION_BINARY_OPS:
        if len(arg_types) != 2 or arg_types[0] != IRType.VEC or arg_types[1] != IRType.VEC:
            raise IRValidationError(f"{op} requires 2 VEC arguments")
        return IRType.SCALAR
    if op in BINARY_ELEMENTWISE_OPS:
        if len(arg_types) != 2:
            raise IRValidationError(f"{op} requires 2 arguments")
        return IRType.VEC if IRType.VEC in arg_types else IRType.SCALAR
    if op in TERNARY_OPS:
        if len(arg_types) != 3 or arg_types[2] != IRType.SCALAR:
            raise IRValidationError(f"{op} requires (T1, T2, SCALAR)")
        return IRType.VEC if (arg_types[0] == IRType.VEC or arg_types[1] == IRType.VEC) else IRType.SCALAR
    raise IRValidationError(f"Unknown IR op: {op!r}")


def make_op_node(op: str, args: Sequence[IRNode]) -> IRNode:
    arg_tup = tuple(args)
    out_type = infer_op_type(op, [a.ir_type for a in arg_tup])
    return IRNode(op=op, ir_type=out_type, args=arg_tup)


def validate_ir_node(
    node: IRNode,
    *,
    max_nodes: int = MAX_NODES_PER_EXPR,
    max_depth: int = MAX_DEPTH,
) -> IRNode:
    if not isinstance(node, IRNode):
        raise IRValidationError("Expected IRNode")
    if node.node_count() > max_nodes:
        raise IRValidationError(f"Expression exceeds {max_nodes} nodes ({node.node_count()})")
    if node.depth() > max_depth:
        raise IRValidationError(f"Expression exceeds depth {max_depth} ({node.depth()})")
    if node.op == "const":
        if node.ir_type != IRType.SCALAR or node.value is None or not math.isfinite(node.value):
            raise IRValidationError("Invalid const node")
        if abs(node.value) > MAX_ABS_CONST:
            raise IRValidationError(f"Constant exceeds bound: {node.value}")
        return node
    if node.op == "var":
        if node.name in VEC_VARS and node.ir_type == IRType.VEC:
            return node
        if node.name in SCALAR_VARS and node.ir_type == IRType.SCALAR:
            return node
        raise IRValidationError(f"Invalid var node: {node.name!r} / {node.ir_type}")
    validated_args = tuple(validate_ir_node(a, max_nodes=max_nodes, max_depth=max_depth) for a in node.args)
    expected_type = infer_op_type(node.op, [a.ir_type for a in validated_args])
    if node.ir_type != expected_type:
        raise IRValidationError(f"Type mismatch on {node.op}: expected {expected_type}, got {node.ir_type}")
    return IRNode(op=node.op, ir_type=expected_type, args=validated_args)


@dataclass(frozen=True)
class AlgIRProgram:
    """Complete typed stateful optimization/update program."""

    m_expr: IRNode
    v_expr: IRNode
    delta_expr: IRNode
    name: str = "candidate"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_ir_node(self.m_expr)
        validate_ir_node(self.v_expr)
        validate_ir_node(self.delta_expr)
        if self.total_nodes() > MAX_TOTAL_NODES:
            raise IRValidationError(
                f"Program exceeds {MAX_TOTAL_NODES} total nodes ({self.total_nodes()})"
            )

    def total_nodes(self) -> int:
        return self.m_expr.node_count() + self.v_expr.node_count() + self.delta_expr.node_count()

    def canonical_json(self) -> str:
        payload = {
            "m_expr": self.m_expr.to_dict(),
            "v_expr": self.v_expr.to_dict(),
            "delta_expr": self.delta_expr.to_dict(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def structural_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "m_expr": self.m_expr.to_dict(),
            "v_expr": self.v_expr.to_dict(),
            "delta_expr": self.delta_expr.to_dict(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AlgIRProgram":
        return cls(
            m_expr=IRNode.from_dict(raw["m_expr"]),
            v_expr=IRNode.from_dict(raw["v_expr"]),
            delta_expr=IRNode.from_dict(raw["delta_expr"]),
            name=str(raw.get("name", "candidate")),
            metadata=dict(raw.get("metadata", {})),
        )

    def describe(self) -> str:
        return (
            f"m_t     = {self.m_expr.to_pretty()}\n"
            f"v_t     = {self.v_expr.to_pretty()}\n"
            f"delta_t = {self.delta_expr.to_pretty()}"
        )


def _ensure_finite_array(arr: Any, where: str) -> Any:
    if isinstance(arr, np.ndarray):
        if not np.all(np.isfinite(arr)):
            raise CandidateDivergenceError(f"Non-finite array in {where}")
        if arr.size and float(np.max(np.abs(arr))) > MAX_ABS_VALUE:
            raise CandidateDivergenceError(f"Overflow magnitude in {where}")
        return arr
    val = float(arr)
    if not math.isfinite(val) or abs(val) > MAX_ABS_VALUE:
        raise CandidateDivergenceError(f"Non-finite or overflowing scalar in {where}: {val}")
    return val


def eval_ir_node(node: IRNode, env: Mapping[str, Any]) -> Any:
    """Evaluates an IRNode using vectorized float64 NumPy / Python float operations."""
    op = node.op
    if op == "const":
        return float(node.value if node.value is not None else 0.0)
    if op == "var":
        return env[node.name]  # type: ignore[index]

    args = node.args
    if op in UNARY_ELEMENTWISE_OPS:
        u = eval_ir_node(args[0], env)
        if op == "neg":
            res = -u
        elif op == "abs":
            res = np.abs(u) if isinstance(u, np.ndarray) else abs(u)
        elif op == "sign":
            res = np.sign(u) if isinstance(u, np.ndarray) else (1.0 if u > 0.0 else (-1.0 if u < 0.0 else 0.0))
        elif op == "sqrt_abs":
            res = np.sqrt(np.abs(u)) if isinstance(u, np.ndarray) else math.sqrt(abs(u))
        elif op == "rsqrt_safe":
            res = (
                1.0 / np.sqrt(np.abs(u) + EPS)
                if isinstance(u, np.ndarray)
                else 1.0 / math.sqrt(abs(u) + EPS)
            )
        elif op == "square":
            if isinstance(u, np.ndarray):
                clipped = np.clip(u, -1e6, 1e6)
                res = clipped * clipped
            else:
                uc = max(-1e6, min(1e6, float(u)))
                res = uc * uc
        elif op == "tanh":
            res = np.tanh(u) if isinstance(u, np.ndarray) else math.tanh(u)
        elif op == "softsign":
            res = u / (1.0 + np.abs(u)) if isinstance(u, np.ndarray) else u / (1.0 + abs(u))
        elif op == "log1p_abs":
            res = np.log1p(np.abs(u)) if isinstance(u, np.ndarray) else math.log1p(abs(u))
        elif op == "clip_unit":
            res = np.clip(u, -1.0, 1.0) if isinstance(u, np.ndarray) else max(-1.0, min(1.0, float(u)))
        elif op == "exp_neg":
            if isinstance(u, np.ndarray):
                res = np.exp(-np.minimum(np.abs(u), 80.0))
            else:
                res = math.exp(-min(abs(float(u)), 80.0))
        else:  # pragma: no cover
            raise IRValidationError(f"Unhandled unary op: {op}")
        return _ensure_finite_array(res, op)

    if op in REDUCTION_UNARY_OPS:
        u = np.asarray(eval_ir_node(args[0], env), dtype=np.float64)
        if op == "rms_norm":
            val = float(np.sqrt(np.mean(u * u) + EPS))
        elif op == "mean_abs":
            val = float(np.mean(np.abs(u)))
        elif op == "max_abs":
            val = float(np.max(np.abs(u))) if u.size else 0.0
        else:  # pragma: no cover
            raise IRValidationError(f"Unhandled reduction op: {op}")
        return _ensure_finite_array(val, op)

    if op == "mean_dot":
        a = np.asarray(eval_ir_node(args[0], env), dtype=np.float64)
        b = np.asarray(eval_ir_node(args[1], env), dtype=np.float64)
        val = float(np.mean(a * b))
        return _ensure_finite_array(val, op)

    if op in BINARY_ELEMENTWISE_OPS:
        a = eval_ir_node(args[0], env)
        b = eval_ir_node(args[1], env)
        if op == "add":
            res = a + b
        elif op == "sub":
            res = a - b
        elif op == "mul":
            res = a * b
        elif op == "div_pos":
            denom = (np.abs(b) if isinstance(b, np.ndarray) else abs(b)) + EPS
            res = a / denom
        elif op == "max":
            res = np.maximum(a, b) if (isinstance(a, np.ndarray) or isinstance(b, np.ndarray)) else max(a, b)
        elif op == "min":
            res = np.minimum(a, b) if (isinstance(a, np.ndarray) or isinstance(b, np.ndarray)) else min(a, b)
        elif op == "clip_sym":
            bound = (np.abs(b) if isinstance(b, np.ndarray) else abs(b)) + EPS
            res = np.clip(a, -bound, bound) if (isinstance(a, np.ndarray) or isinstance(bound, np.ndarray)) else max(-bound, min(bound, a))
        else:  # pragma: no cover
            raise IRValidationError(f"Unhandled binary op: {op}")
        return _ensure_finite_array(res, op)

    if op == "lerp":
        a = eval_ir_node(args[0], env)
        b = eval_ir_node(args[1], env)
        w_raw = float(eval_ir_node(args[2], env))
        w = max(0.0, min(1.0, w_raw))
        res = (1.0 - w) * a + w * b
        return _ensure_finite_array(res, op)

    raise IRValidationError(f"Unhandled IR op: {op!r}")


@dataclass
class OptimizerState:
    """Mutable stateful registers carried across optimization steps."""

    m: np.ndarray
    v: np.ndarray
    prev_g: np.ndarray
    prev_x: np.ndarray
    t: int = 1

    @classmethod
    def zeros_like(cls, x: np.ndarray) -> "OptimizerState":
        shape = x.shape
        return cls(
            m=np.zeros(shape, dtype=np.float64),
            v=np.zeros(shape, dtype=np.float64),
            prev_g=np.zeros(shape, dtype=np.float64),
            prev_x=np.array(x, dtype=np.float64, copy=True),
            t=1,
        )


_DEFAULT_PLANNER: Any = None


def _default_adaptive_backend(dim: int) -> tuple[str, tuple[str, ...]]:
    global _DEFAULT_PLANNER
    if _DEFAULT_PLANNER is None:
        from .planner import AdaptiveExecutionPlanner

        _DEFAULT_PLANNER = AdaptiveExecutionPlanner()
    from .planner import WorkloadSpec

    decision = _DEFAULT_PLANNER.plan(WorkloadSpec(dim=max(1, dim), steps=1))
    return decision.backend, decision.fallback_chain


def step_program(
    program: AlgIRProgram,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
    *,
    backend: Optional[str] = None,
    compiled: Any = None,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    """Executes one stateful step of an AlgIRProgram on vector parameters x and gradients g."""
    if backend != "reference_ast":
        from .backends import execute_step

        if backend is None or backend == "auto":
            chosen, fb = _default_adaptive_backend(int(np.asarray(x).size))
        else:
            chosen = backend
            fb = ("native_c", "compiled_numpy", "pure_python")
        return execute_step(
            program,
            state,
            g,
            x,
            lr,
            backend=chosen,
            compiled=compiled,
            fallback_chain=fb,
        )

    g_arr = np.asarray(g, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    _ensure_finite_array(g_arr, "grad_input")
    _ensure_finite_array(x_arr, "param_input")

    gn = float(np.sqrt(np.mean(g_arr * g_arr) + EPS))
    xn = float(np.sqrt(np.mean(x_arr * x_arr) + EPS))
    env: dict[str, Any] = {
        "g": g_arr,
        "x": x_arr,
        "m": state.m,
        "v": state.v,
        "prev_g": state.prev_g,
        "prev_x": state.prev_x,
        "t": float(state.t),
        "lr": float(lr),
        "gn": gn,
        "xn": xn,
    }

    new_m_raw = eval_ir_node(program.m_expr, env)
    new_v_raw = eval_ir_node(program.v_expr, env)
    new_m = np.array(np.broadcast_to(new_m_raw, x_arr.shape), dtype=np.float64, copy=True)
    new_v = np.array(np.broadcast_to(new_v_raw, x_arr.shape), dtype=np.float64, copy=True)
    _ensure_finite_array(new_m, "new_m")
    _ensure_finite_array(new_v, "new_v")

    env["m"] = new_m
    env["v"] = new_v
    delta_raw = eval_ir_node(program.delta_expr, env)
    delta = np.array(np.broadcast_to(delta_raw, x_arr.shape), dtype=np.float64, copy=True)
    _ensure_finite_array(delta, "delta")

    new_x = x_arr - float(lr) * delta
    _ensure_finite_array(new_x, "new_x")
    new_state = OptimizerState(
        m=new_m,
        v=new_v,
        prev_g=g_arr.copy(),
        prev_x=x_arr.copy(),
        t=state.t + 1,
    )
    return new_x, new_state, delta


def extract_constants(node: IRNode) -> list[float]:
    """Extracts all scalar constant values in deterministic pre-order traversal."""
    out: list[float] = []
    if node.op == "const":
        out.append(float(node.value if node.value is not None else 0.0))
    for arg in node.args:
        out.extend(extract_constants(arg))
    return out


def replace_constants(node: IRNode, values: Sequence[float], idx: list[int]) -> IRNode:
    """Returns a copy of node with constants replaced in pre-order traversal."""
    if node.op == "const":
        val = float(values[idx[0]])
        idx[0] += 1
        return const_node(val)
    if not node.args:
        return node
    new_args = tuple(replace_constants(arg, values, idx) for arg in node.args)
    return IRNode(op=node.op, ir_type=node.ir_type, args=new_args)


def program_extract_constants(program: AlgIRProgram) -> list[float]:
    return (
        extract_constants(program.m_expr)
        + extract_constants(program.v_expr)
        + extract_constants(program.delta_expr)
    )


def program_with_constants(program: AlgIRProgram, values: Sequence[float]) -> AlgIRProgram:
    idx = [0]
    m_new = replace_constants(program.m_expr, values, idx)
    v_new = replace_constants(program.v_expr, values, idx)
    d_new = replace_constants(program.delta_expr, values, idx)
    return AlgIRProgram(
        m_expr=m_new,
        v_expr=v_new,
        delta_expr=d_new,
        name=program.name,
        metadata=dict(program.metadata),
    )


def make_baseline_programs() -> dict[str, AlgIRProgram]:
    """Constructs exact AlgIR representations of 9 canonical human/discovered optimizers."""
    g = var_node("g")
    x = var_node("x")
    m = var_node("m")
    v = var_node("v")
    t = var_node("t")

    def op(name: str, *args: IRNode) -> IRNode:
        return make_op_node(name, args)

    c0 = const_node(0.0)
    c1 = const_node(1.0)
    b1 = const_node(0.9)
    b2 = const_node(0.999)
    # Exact log factors for bias correction: beta^t = exp(-(-ln(beta)) * t)
    neg_ln_09 = const_node(-math.log(0.9))
    neg_ln_0999 = const_node(-math.log(0.999))

    sgd = AlgIRProgram(m_expr=g, v_expr=c0, delta_expr=g, name="sgd")

    momentum = AlgIRProgram(
        m_expr=op("add", op("mul", b1, m), g),
        v_expr=c0,
        delta_expr=m,
        name="momentum",
    )

    nesterov = AlgIRProgram(
        m_expr=op("add", op("mul", b1, m), g),
        v_expr=c0,
        delta_expr=op("add", op("mul", b1, m), g),
        name="nesterov",
    )

    sign_sgd = AlgIRProgram(
        m_expr=g,
        v_expr=c0,
        delta_expr=op("sign", g),
        name="sign_sgd",
    )

    adagrad = AlgIRProgram(
        m_expr=g,
        v_expr=op("add", v, op("square", g)),
        delta_expr=op("mul", g, op("rsqrt_safe", v)),
        name="adagrad",
    )

    rmsprop = AlgIRProgram(
        m_expr=g,
        v_expr=op("lerp", op("square", g), v, const_node(0.99)),
        delta_expr=op("mul", g, op("rsqrt_safe", v)),
        name="rmsprop",
    )

    adam_bc1 = op("sub", c1, op("exp_neg", op("mul", neg_ln_09, t)))
    adam_bc2 = op("sub", c1, op("exp_neg", op("mul", neg_ln_0999, t)))
    adam_m_hat = op("div_pos", m, adam_bc1)
    adam_v_hat = op("div_pos", v, adam_bc2)
    adam_step = op("mul", adam_m_hat, op("rsqrt_safe", adam_v_hat))

    adam = AlgIRProgram(
        m_expr=op("lerp", g, m, b1),
        v_expr=op("lerp", op("square", g), v, b2),
        delta_expr=adam_step,
        name="adam",
    )

    adamw = AlgIRProgram(
        m_expr=op("lerp", g, m, b1),
        v_expr=op("lerp", op("square", g), v, b2),
        delta_expr=op("add", adam_step, op("mul", const_node(0.01), x)),
        name="adamw",
    )

    # Lion (Chen et al., NeurIPS 2023): c_t = lerp(g, m_{t-1}, 0.9) stored in v_t while m_t = lerp(g, m_{t-1}, 0.99)
    lion = AlgIRProgram(
        m_expr=op("lerp", g, m, const_node(0.99)),
        v_expr=op("lerp", g, m, b1),
        delta_expr=op("sign", v),
        name="lion",
    )

    return {
        "sgd": sgd,
        "momentum": momentum,
        "nesterov": nesterov,
        "sign_sgd": sign_sgd,
        "adagrad": adagrad,
        "rmsprop": rmsprop,
        "adam": adam,
        "adamw": adamw,
        "lion": lion,
    }
