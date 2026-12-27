"""Multi-Representation Intelligence IR (`v75-ir/1.0.0`) & Exact IEEE-754 Binary64 Reference Engine.

Enforces AGKTI contract `v75-fp64-exact-v1`:
- `COMMUTATIVE_OPS = {"add", "mul", "mean_dot"}` only (`max`/`min` strictly non-commutative).
- Non-finite operands & outputs trap identically to `rust/amde_v75_core`.
- `m_expr` and `v_expr` both observe OLD `(m, v)`; `delta_expr` observes NEW `(m, v)`.
- Unfused `x - lr * delta` across all elements.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping

from amde_v75 import IR_SCHEMA_VERSION
from amde_v75.core import DivergenceError, ValidationError, strict_json_dumps

EPS = 1e-8
MAX_ABS_CONST = 1e4
MAX_ABS_VALUE = 1e12
MAX_DEPTH = 16
MAX_NODES = 256

UNARY_OPS = frozenset({"neg", "abs", "sign", "sqrt_abs", "rsqrt_safe", "square", "tanh", "softsign", "log1p_abs", "clip_unit", "exp_neg"})
BINARY_OPS = frozenset({"add", "sub", "mul", "div_pos", "max", "min", "clip_sym"})
REDUCTION_OPS = frozenset({"rms_norm", "mean_abs", "max_abs"})
TERNARY_OPS = frozenset({"lerp"})
COMMUTATIVE_OPS = frozenset({"add", "mul", "mean_dot"})
SCALAR_VARS = frozenset({"t", "lr", "gn", "xn"})
VEC_VARS = frozenset({"g", "x", "m", "v", "prev_g", "prev_x"})
ALL_OPS = UNARY_OPS | BINARY_OPS | REDUCTION_OPS | TERNARY_OPS | frozenset({"mean_dot", "const", "var"})


@dataclass(frozen=True)
class IRNode:
    op: str
    ir_type: str  # "scalar" | "vec"
    args: tuple["IRNode", ...] = ()
    value: float | None = None
    name: str | None = None

    def node_count(self) -> int:
        return 1 + sum(a.node_count() for a in self.args)

    def depth(self) -> int:
        return 1 if not self.args else 1 + max(a.depth() for a in self.args)

    def validate(self, cur_depth: int = 1) -> None:
        if cur_depth > MAX_DEPTH:
            raise ValidationError(f"IR depth exceeds {MAX_DEPTH}")
        if self.ir_type not in ("scalar", "vec"):
            raise ValidationError(f"Invalid IR type: {self.ir_type!r}")
        if self.op == "const":
            if self.ir_type != "scalar" or self.args or self.value is None or isinstance(self.value, bool):
                raise ValidationError("const must be scalar with numeric value and 0 args")
            if not math.isfinite(self.value) or abs(self.value) > MAX_ABS_CONST:
                raise ValidationError(f"const {self.value!r} outside +/-{MAX_ABS_CONST}")
            return
        if self.op == "var":
            if self.args or not self.name:
                raise ValidationError("var requires name and 0 args")
            if self.name in SCALAR_VARS:
                if self.ir_type != "scalar":
                    raise ValidationError(f"var '{self.name}' must be scalar")
            elif self.name in VEC_VARS:
                if self.ir_type != "vec":
                    raise ValidationError(f"var '{self.name}' must be vec")
            else:
                raise ValidationError(f"unknown var '{self.name}'")
            return
        if self.op in UNARY_OPS:
            if len(self.args) != 1 or self.args[0].ir_type != self.ir_type:
                raise ValidationError(f"unary op '{self.op}' arity/type mismatch")
            self.args[0].validate(cur_depth + 1)
            return
        if self.op in REDUCTION_OPS:
            if self.ir_type != "scalar" or len(self.args) != 1 or self.args[0].ir_type != "vec":
                raise ValidationError(f"reduction op '{self.op}' must map vec->scalar")
            self.args[0].validate(cur_depth + 1)
            return
        if self.op == "mean_dot":
            if self.ir_type != "scalar" or len(self.args) != 2 or any(a.ir_type != "vec" for a in self.args):
                raise ValidationError("mean_dot must map (vec,vec)->scalar")
            for a in self.args:
                a.validate(cur_depth + 1)
            return
        if self.op in BINARY_OPS:
            if len(self.args) != 2:
                raise ValidationError(f"binary op '{self.op}' requires 2 args")
            expected = "vec" if any(a.ir_type == "vec" for a in self.args) else "scalar"
            if self.ir_type != expected:
                raise ValidationError(f"binary op '{self.op}' output type mismatch")
            for a in self.args:
                a.validate(cur_depth + 1)
            return
        if self.op == "lerp":
            if len(self.args) != 3 or self.args[2].ir_type != "scalar":
                raise ValidationError("lerp requires (a, b, scalar w)")
            expected = "vec" if (self.args[0].ir_type == "vec" or self.args[1].ir_type == "vec") else "scalar"
            if self.ir_type != expected:
                raise ValidationError("lerp output type mismatch")
            for a in self.args:
                a.validate(cur_depth + 1)
            return
        raise ValidationError(f"Unknown or disallowed IR op: {self.op!r}")

    def to_dict(self) -> dict[str, Any]:
        if self.op == "const":
            return {"op": "const", "type": "scalar", "value": float(self.value if self.value is not None else 0.0)}
        if self.op == "var":
            return {"name": self.name, "op": "var", "type": self.ir_type}
        return {"args": [a.to_dict() for a in self.args], "op": self.op, "type": self.ir_type}

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any], _depth: int = 1) -> "IRNode":
        if _depth > MAX_DEPTH:
            raise ValidationError(f"IR depth exceeds {MAX_DEPTH}")
        raw_args = obj.get("args", ())
        if not isinstance(raw_args, (list, tuple)):
            raise ValidationError("IR args must be a list/tuple")
        args = tuple(cls.from_dict(a, _depth + 1) for a in raw_args)
        raw_val = obj.get("value")
        if raw_val is None:
            val: float | None = None
        elif isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValidationError(f"IR const value must be finite number, got {raw_val!r}")
        else:
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValidationError(f"IR const value must be finite, got {raw_val!r}")
        return cls(op=str(obj["op"]), ir_type=str(obj["type"]), args=args, value=val, name=obj.get("name"))


@dataclass(frozen=True)
class IRProgram:
    name: str
    m_expr: IRNode
    v_expr: IRNode
    delta_expr: IRNode

    def validate(self) -> None:
        # Single-pass validation avoids redundant node_count() tree walk.
        for lbl, n in (("m_expr", self.m_expr), ("v_expr", self.v_expr), ("delta_expr", self.delta_expr)):
            _validate_node_counted(n, lbl)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "m_expr": self.m_expr.to_dict(), "v_expr": self.v_expr.to_dict(), "delta_expr": self.delta_expr.to_dict()}

    def canonical_json(self) -> str:
        body = {"delta_expr": self.delta_expr.to_dict(), "m_expr": self.m_expr.to_dict(), "v_expr": self.v_expr.to_dict()}
        return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def structural_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, obj: Mapping[str, Any]) -> "IRProgram":
        return cls(
            name=str(obj.get("name", "unnamed")),
            m_expr=IRNode.from_dict(obj["m_expr"]),
            v_expr=IRNode.from_dict(obj["v_expr"]),
            delta_expr=IRNode.from_dict(obj["delta_expr"]),
        )


@dataclass(frozen=True)
class IntelligencePlanIR:
    """Multi-representation V7.5 plan envelope linking dataset, transform, pipeline, resources, and verification."""

    plan_id: str
    schema_version: str
    dataset_ref: dict[str, Any]
    transforms: list[dict[str, Any]]
    algorithm: dict[str, Any]
    execution_plan: dict[str, Any]
    resource_constraints: dict[str, Any]
    verification_constraints: dict[str, Any]
    provenance: dict[str, Any]

    def validate(self) -> None:
        if self.schema_version != IR_SCHEMA_VERSION:
            raise ValidationError(f"Unsupported IR schema_version {self.schema_version!r}, expected {IR_SCHEMA_VERSION!r}")
        for req in ("plan_id",):
            if not getattr(self, req):
                raise ValidationError(f"Missing {req}")
        if "dataset_id" not in self.dataset_ref or "content_sha256" not in self.dataset_ref:
            raise ValidationError("dataset_ref requires dataset_id and content_sha256")
        if "max_memory_mb" not in self.resource_constraints or "max_threads" not in self.resource_constraints:
            raise ValidationError("resource_constraints requires max_memory_mb and max_threads")

    def to_json(self) -> str:
        self.validate()
        return strict_json_dumps(self.__dict__, sort_keys=True)


def _validate_node_counted(node: IRNode, label: str) -> None:
    """Single-pass iterative-stack depth + node-count + op/type validator."""
    stack: list[tuple[IRNode, int]] = [(node, 1)]
    cnt = 0
    while stack:
        cur, d = stack.pop()
        cnt += 1
        if cnt > MAX_NODES:
            raise ValidationError(f"{label} exceeds {MAX_NODES} nodes")
        if d > MAX_DEPTH:
            raise ValidationError(f"IR depth exceeds {MAX_DEPTH}")
        op = cur.op
        it = cur.ir_type
        if it not in ("scalar", "vec"):
            raise ValidationError(f"Invalid IR type: {it!r}")
        if op == "const":
            if it != "scalar" or cur.args or cur.value is None or isinstance(cur.value, bool):
                raise ValidationError("const must be scalar with numeric value and 0 args")
            if not math.isfinite(cur.value) or abs(cur.value) > MAX_ABS_CONST:
                raise ValidationError(f"const {cur.value!r} outside +/-{MAX_ABS_CONST}")
        elif op == "var":
            if cur.args or not cur.name:
                raise ValidationError("var requires name and 0 args")
            if cur.name in SCALAR_VARS:
                if it != "scalar":
                    raise ValidationError(f"var '{cur.name}' must be scalar")
            elif cur.name in VEC_VARS:
                if it != "vec":
                    raise ValidationError(f"var '{cur.name}' must be vec")
            else:
                raise ValidationError(f"unknown var '{cur.name}'")
        elif op in UNARY_OPS:
            if len(cur.args) != 1 or cur.args[0].ir_type != it:
                raise ValidationError(f"unary op '{op}' arity/type mismatch")
            stack.append((cur.args[0], d + 1))
        elif op in REDUCTION_OPS:
            if it != "scalar" or len(cur.args) != 1 or cur.args[0].ir_type != "vec":
                raise ValidationError(f"reduction op '{op}' must map vec->scalar")
            stack.append((cur.args[0], d + 1))
        elif op == "mean_dot":
            if it != "scalar" or len(cur.args) != 2 or any(a.ir_type != "vec" for a in cur.args):
                raise ValidationError("mean_dot must map (vec,vec)->scalar")
            for a in cur.args:
                stack.append((a, d + 1))
        elif op in BINARY_OPS:
            if len(cur.args) != 2:
                raise ValidationError(f"binary op '{op}' requires 2 args")
            expected = "vec" if any(a.ir_type == "vec" for a in cur.args) else "scalar"
            if it != expected:
                raise ValidationError(f"binary op '{op}' output type mismatch")
            for a in cur.args:
                stack.append((a, d + 1))
        elif op == "lerp":
            if len(cur.args) != 3 or cur.args[2].ir_type != "scalar":
                raise ValidationError("lerp requires (a, b, scalar w)")
            expected = "vec" if (cur.args[0].ir_type == "vec" or cur.args[1].ir_type == "vec") else "scalar"
            if it != expected:
                raise ValidationError("lerp output type mismatch")
            for a in cur.args:
                stack.append((a, d + 1))
        else:
            raise ValidationError(f"Unknown or disallowed IR op: {op!r}")


_ISFINITE = math.isfinite
_MAX_ABS = MAX_ABS_VALUE


def _check_finite(val: float, label: str) -> float:
    if not _ISFINITE(val) or val > _MAX_ABS or val < -_MAX_ABS:
        raise DivergenceError(f"non-finite/overflow {label}: {val!r}")
    return val


def _eval_unary_scalar(op: str, u: float) -> float:
    if not _ISFINITE(u) or u > _MAX_ABS or u < -_MAX_ABS:
        raise DivergenceError(f"non-finite/overflow {op}: {u!r}")
    if op == "neg":
        r = -u
    elif op == "abs":
        r = abs(u)
    elif op == "sign":
        r = 1.0 if u > 0.0 else (-1.0 if u < 0.0 else 0.0)
    elif op == "sqrt_abs":
        r = math.sqrt(abs(u))
    elif op == "rsqrt_safe":
        r = 1.0 / math.sqrt(abs(u) + EPS)
    elif op == "square":
        uc = -1e6 if u < -1e6 else (1e6 if u > 1e6 else u)
        r = uc * uc
    elif op == "tanh":
        r = math.tanh(u)
    elif op == "softsign":
        r = u / (1.0 + abs(u))
    elif op == "log1p_abs":
        r = math.log1p(abs(u))
    elif op == "clip_unit":
        r = -1.0 if u < -1.0 else (1.0 if u > 1.0 else u)
    elif op == "exp_neg":
        au = abs(u)
        r = math.exp(-(80.0 if au > 80.0 else au))
    else:
        raise ValidationError(f"unknown unary op {op!r}")
    if not _ISFINITE(r) or r > _MAX_ABS or r < -_MAX_ABS:
        raise DivergenceError(f"non-finite/overflow {op}: {r!r}")
    return r


def _eval_binary_scalar(op: str, a: float, b: float) -> float:
    if not _ISFINITE(a) or a > _MAX_ABS or a < -_MAX_ABS or not _ISFINITE(b) or b > _MAX_ABS or b < -_MAX_ABS:
        raise DivergenceError(f"non-finite/overflow {op}: {a!r}, {b!r}")
    if op == "add":
        r = a + b
    elif op == "sub":
        r = a - b
    elif op == "mul":
        r = a * b
    elif op == "div_pos":
        r = a / (abs(b) + EPS)
    elif op == "max":
        r = b if a < b else a
    elif op == "min":
        r = b if b < a else a
    elif op == "clip_sym":
        bnd = abs(b) + EPS
        r = -bnd if a < -bnd else (bnd if a > bnd else a)
    else:
        raise ValidationError(f"unknown binary op {op!r}")
    if not _ISFINITE(r) or r > _MAX_ABS or r < -_MAX_ABS:
        raise DivergenceError(f"non-finite/overflow {op}: {r!r}")
    return r


def _eval_const_op(op: str, vals: list[float]) -> float | None:
    try:
        if op in UNARY_OPS:
            return _eval_unary_scalar(op, vals[0])
        if op in BINARY_OPS:
            return _eval_binary_scalar(op, vals[0], vals[1])
        if op == "lerp":
            w = max(0.0, min(1.0, _check_finite(vals[2], "lerp.w")))
            return _check_finite((1.0 - w) * _check_finite(vals[0], "lerp.a") + w * _check_finite(vals[1], "lerp.b"), "lerp")
    except (DivergenceError, ValidationError):
        return None
    return None


def canonicalize_node(node: IRNode) -> IRNode:
    args = [canonicalize_node(a) for a in node.args]
    if node.op == "neg" and len(args) == 1 and args[0].op == "neg" and len(args[0].args) == 1:
        return args[0].args[0]
    if node.op in COMMUTATIVE_OPS and len(args) == 2:
        k0 = (args[0].node_count(), args[0].depth(), args[0].canonical_json())
        k1 = (args[1].node_count(), args[1].depth(), args[1].canonical_json())
        if k0 > k1:
            args[0], args[1] = args[1], args[0]
    if args and all(a.op == "const" for a in args):
        # Preserve IEEE-754 signed zero (-0.0 is falsy in Python; `or 0.0` broke Rust parity, H-04).
        folded = _eval_const_op(node.op, [0.0 if a.value is None else float(a.value) for a in args])
        if folded is not None and math.isfinite(folded) and abs(folded) <= MAX_ABS_CONST:
            return IRNode(op="const", ir_type="scalar", value=folded)
    return IRNode(op=node.op, ir_type=node.ir_type, args=tuple(args), value=node.value, name=node.name)


def canonicalize_program_ref(prog: IRProgram) -> tuple[IRProgram, str]:
    prog.validate()
    canon = IRProgram(
        name=prog.name,
        m_expr=canonicalize_node(prog.m_expr),
        v_expr=canonicalize_node(prog.v_expr),
        delta_expr=canonicalize_node(prog.delta_expr),
    )
    return canon, canon.structural_hash()


def _as_vec(val: float | list[float], dim: int) -> list[float]:
    return val if isinstance(val, list) else [val] * dim


def _seq_sum(values: Any) -> float:
    """Explicit left-to-right IEEE-754 summation matching Rust `Iterator::sum` & Python 3.10 (DEF-V75-005).

    Avoids CPython 3.12+ Neumaier-compensated `sum()` drifting 1 ULP from Rust and Python 3.10.
    """
    acc = 0.0
    for val in values:
        acc += val
    return acc


def _eval_node(node: IRNode, env: Mapping[str, float | list[float]], dim: int) -> float | list[float]:
    op = node.op
    isf = _ISFINITE
    mav = _MAX_ABS
    if op == "const":
        # Preserve IEEE-754 signed zero (-0.0 is falsy in Python; `or 0.0` broke Rust parity, H-04).
        val = 0.0 if node.value is None else float(node.value)
        if not isf(val) or val > mav or val < -mav:
            raise DivergenceError(f"non-finite/overflow const: {val!r}")
        return val
    if op == "var":
        v = env[node.name]  # type: ignore[index]
        if isinstance(v, list):
            for x in v:
                if not isf(x) or x > mav or x < -mav:
                    raise DivergenceError(f"non-finite/overflow {node.name or 'var'}: {x!r}")
            return list(v)
        if not isf(v) or v > mav or v < -mav:
            raise DivergenceError(f"non-finite/overflow {node.name or 'var'}: {v!r}")
        return v
    if op in UNARY_OPS:
        u = _eval_node(node.args[0], env, dim)
        return [_eval_unary_scalar(op, x) for x in u] if isinstance(u, list) else _eval_unary_scalar(op, u)
    if op in REDUCTION_OPS:
        uv = _as_vec(_eval_node(node.args[0], env, dim), dim)
        if not uv:
            return 0.0
        for x in uv:
            if not isf(x) or x > mav or x < -mav:
                raise DivergenceError(f"non-finite/overflow {op}: {x!r}")
        if op == "rms_norm":
            r = math.sqrt(_seq_sum(x * x for x in uv) / len(uv) + EPS)
        elif op == "mean_abs":
            r = _seq_sum(abs(x) for x in uv) / len(uv)
        else:
            acc = 0.0
            for x in uv:
                ax = abs(x)
                if acc < ax:
                    acc = ax
            r = acc
        if not isf(r) or r > mav or r < -mav:
            raise DivergenceError(f"non-finite/overflow {op}: {r!r}")
        return r
    if op == "mean_dot":
        a = _as_vec(_eval_node(node.args[0], env, dim), dim)
        b = _as_vec(_eval_node(node.args[1], env, dim), dim)
        if not a:
            return 0.0
        s = 0.0
        for av, bv in zip(a, b, strict=True):
            if not isf(av) or av > mav or av < -mav or not isf(bv) or bv > mav or bv < -mav:
                raise DivergenceError("non-finite/overflow mean_dot")
            s += av * bv
        r = s / len(a)
        if not isf(r) or r > mav or r < -mav:
            raise DivergenceError(f"non-finite/overflow mean_dot: {r!r}")
        return r
    if op in BINARY_OPS:
        a = _eval_node(node.args[0], env, dim)
        b = _eval_node(node.args[1], env, dim)
        if isinstance(a, list) or isinstance(b, list):
            av, bv = _as_vec(a, dim), _as_vec(b, dim)
            return [_eval_binary_scalar(op, av[i], bv[i]) for i in range(dim)]
        return _eval_binary_scalar(op, a, b)
    if op == "lerp":
        a = _eval_node(node.args[0], env, dim)
        b = _eval_node(node.args[1], env, dim)
        wf = float(_eval_node(node.args[2], env, dim))  # type: ignore[arg-type]
        if not isf(wf) or wf > mav or wf < -mav:
            raise DivergenceError(f"non-finite/overflow lerp.w: {wf!r}")
        w = 0.0 if wf < 0.0 else (1.0 if wf > 1.0 else wf)
        one_m_w = 1.0 - w
        if isinstance(a, list) or isinstance(b, list):
            av, bv = _as_vec(a, dim), _as_vec(b, dim)
            out: list[float] = []
            for i in range(dim):
                ai = av[i]
                bi = bv[i]
                if not isf(ai) or ai > mav or ai < -mav or not isf(bi) or bi > mav or bi < -mav:
                    raise DivergenceError("non-finite/overflow lerp")
                rv = one_m_w * ai + w * bi
                if not isf(rv) or rv > mav or rv < -mav:
                    raise DivergenceError(f"non-finite/overflow lerp: {rv!r}")
                out.append(rv)
            return out
        if not isf(a) or a > mav or a < -mav or not isf(b) or b > mav or b < -mav:
            raise DivergenceError("non-finite/overflow lerp")
        rv = one_m_w * a + w * b
        if not isf(rv) or rv > mav or rv < -mav:
            raise DivergenceError(f"non-finite/overflow lerp: {rv!r}")
        return rv
    raise ValidationError(f"Unhandled op: {op!r}")


def step_program_ref(
    prog: IRProgram,
    g: list[float],
    x: list[float],
    m: list[float],
    v: list[float],
    prev_g: list[float],
    prev_x: list[float],
    t: float,
    lr: float,
) -> tuple[list[float], list[float], list[float], list[float]]:
    prog.validate()
    dim = len(x)
    if any(len(arr) != dim for arr in (g, m, v, prev_g, prev_x)):
        raise ValidationError("input vector length mismatch")
    isf = _ISFINITE
    mav = _MAX_ABS
    for lbl, arr in (("g", g), ("x", x), ("m", m), ("v", v), ("prev_g", prev_g), ("prev_x", prev_x)):
        for val in arr:
            if not isf(val) or val > mav or val < -mav:
                raise DivergenceError(f"non-finite/overflow {lbl}: {val!r}")
    if not isf(t) or t > mav or t < -mav:
        raise DivergenceError(f"non-finite/overflow t: {t!r}")
    if not isf(lr) or lr > mav or lr < -mav:
        raise DivergenceError(f"non-finite/overflow lr: {lr!r}")
    gn = math.sqrt(EPS) if dim == 0 else math.sqrt(_seq_sum(u * u for u in g) / dim + EPS)
    xn = math.sqrt(EPS) if dim == 0 else math.sqrt(_seq_sum(u * u for u in x) / dim + EPS)

    env_old: dict[str, float | list[float]] = {"g": g, "x": x, "m": m, "v": v, "prev_g": prev_g, "prev_x": prev_x, "t": t, "lr": lr, "gn": gn, "xn": xn}
    new_m = _as_vec(_eval_node(prog.m_expr, env_old, dim), dim)
    new_v = _as_vec(_eval_node(prog.v_expr, env_old, dim), dim)
    for val in new_m:
        if not isf(val) or val > mav or val < -mav:
            raise DivergenceError(f"non-finite/overflow new_m: {val!r}")
    for val in new_v:
        if not isf(val) or val > mav or val < -mav:
            raise DivergenceError(f"non-finite/overflow new_v: {val!r}")

    env_new = dict(env_old)
    env_new["m"] = new_m
    env_new["v"] = new_v
    delta = _as_vec(_eval_node(prog.delta_expr, env_new, dim), dim)
    new_x: list[float] = []
    for i in range(dim):
        dv = delta[i]
        if not isf(dv) or dv > mav or dv < -mav:
            raise DivergenceError(f"non-finite/overflow delta: {dv!r}")
        nx = x[i] - lr * dv
        if not isf(nx) or nx > mav or nx < -mav:
            raise DivergenceError(f"non-finite/overflow new_x: {nx!r}")
        new_x.append(nx)
    return new_x, new_m, new_v, delta


def _compile_expr(root: IRNode) -> tuple[tuple[Any, ...], ...]:
    """Flatten a validated IRNode AST into post-order stack instructions (exact left-to-right semantics)."""
    insns: list[tuple[Any, ...]] = []
    # Explicit post-order walk preserving exact argument evaluation order.
    stack: list[tuple[IRNode, bool]] = [(root, False)]
    while stack:
        node, ready = stack.pop()
        op = node.op
        if op == "const":
            insns.append(("const", 0.0 if node.value is None else float(node.value)))
        elif op == "var":
            insns.append(("var", node.name))
        elif ready:
            insns.append((op, len(node.args)))
        else:
            stack.append((node, True))
            for a in reversed(node.args):
                stack.append((a, False))
    return tuple(insns)


def _exec_compiled_expr(
    insns: tuple[tuple[Any, ...], ...],
    env: Mapping[str, float | list[float]],
    dim: int,
) -> float | list[float]:
    isf = _ISFINITE
    mav = _MAX_ABS
    stk: list[float | list[float]] = []
    push = stk.append
    pop = stk.pop
    for insn in insns:
        op = insn[0]
        if op == "const":
            val = insn[1]
            if not isf(val) or val > mav or val < -mav:
                raise DivergenceError(f"non-finite/overflow const: {val!r}")
            push(val)
        elif op == "var":
            name = insn[1]
            v = env[name]
            if isinstance(v, list):
                for x in v:
                    if not isf(x) or x > mav or x < -mav:
                        raise DivergenceError(f"non-finite/overflow {name or 'var'}: {x!r}")
                push(list(v))
            else:
                if not isf(v) or v > mav or v < -mav:
                    raise DivergenceError(f"non-finite/overflow {name or 'var'}: {v!r}")
                push(v)
        elif op in UNARY_OPS:
            u = pop()
            if isinstance(u, list):
                push([_eval_unary_scalar(op, x) for x in u])
            else:
                push(_eval_unary_scalar(op, u))
        elif op in REDUCTION_OPS:
            raw_u = pop()
            uv = raw_u if isinstance(raw_u, list) else [raw_u] * dim
            if not uv:
                push(0.0)
                continue
            for x in uv:
                if not isf(x) or x > mav or x < -mav:
                    raise DivergenceError(f"non-finite/overflow {op}: {x!r}")
            if op == "rms_norm":
                acc = 0.0
                for x in uv:
                    acc += x * x
                r = math.sqrt(acc / len(uv) + EPS)
            elif op == "mean_abs":
                acc = 0.0
                for x in uv:
                    acc += abs(x)
                r = acc / len(uv)
            else:
                acc = 0.0
                for x in uv:
                    ax = abs(x)
                    if acc < ax:
                        acc = ax
                r = acc
            if not isf(r) or r > mav or r < -mav:
                raise DivergenceError(f"non-finite/overflow {op}: {r!r}")
            push(r)
        elif op == "mean_dot":
            raw_b = pop()
            raw_a = pop()
            av = raw_a if isinstance(raw_a, list) else [raw_a] * dim
            bv = raw_b if isinstance(raw_b, list) else [raw_b] * dim
            if not av:
                push(0.0)
                continue
            s = 0.0
            for a_i, b_i in zip(av, bv, strict=True):
                if not isf(a_i) or a_i > mav or a_i < -mav or not isf(b_i) or b_i > mav or b_i < -mav:
                    raise DivergenceError("non-finite/overflow mean_dot")
                s += a_i * b_i
            r = s / len(av)
            if not isf(r) or r > mav or r < -mav:
                raise DivergenceError(f"non-finite/overflow mean_dot: {r!r}")
            push(r)
        elif op in BINARY_OPS:
            b = pop()
            a = pop()
            if isinstance(a, list) or isinstance(b, list):
                av = a if isinstance(a, list) else [a] * dim
                bv = b if isinstance(b, list) else [b] * dim
                push([_eval_binary_scalar(op, av[i], bv[i]) for i in range(dim)])
            else:
                push(_eval_binary_scalar(op, a, b))
        elif op == "lerp":
            wf_raw = pop()
            b = pop()
            a = pop()
            wf = float(wf_raw)  # type: ignore[arg-type]
            if not isf(wf) or wf > mav or wf < -mav:
                raise DivergenceError(f"non-finite/overflow lerp.w: {wf!r}")
            w = 0.0 if wf < 0.0 else (1.0 if wf > 1.0 else wf)
            one_m_w = 1.0 - w
            if isinstance(a, list) or isinstance(b, list):
                av = a if isinstance(a, list) else [a] * dim
                bv = b if isinstance(b, list) else [b] * dim
                out: list[float] = []
                for i in range(dim):
                    ai = av[i]
                    bi = bv[i]
                    if not isf(ai) or ai > mav or ai < -mav or not isf(bi) or bi > mav or bi < -mav:
                        raise DivergenceError("non-finite/overflow lerp")
                    rv = one_m_w * ai + w * bi
                    if not isf(rv) or rv > mav or rv < -mav:
                        raise DivergenceError(f"non-finite/overflow lerp: {rv!r}")
                    out.append(rv)
                push(out)
            else:
                if not isf(a) or a > mav or a < -mav or not isf(b) or b > mav or b < -mav:
                    raise DivergenceError("non-finite/overflow lerp")
                rv = one_m_w * a + w * b
                if not isf(rv) or rv > mav or rv < -mav:
                    raise DivergenceError(f"non-finite/overflow lerp: {rv!r}")
                push(rv)
        else:
            raise ValidationError(f"Unhandled op: {op!r}")
    return stk[0]


@dataclass(frozen=True)
class CompiledIRProgram:
    """Validated flat-bytecode representation of an immutable `IRProgram` (0-ULP parity with `step_program_ref`)."""

    program: IRProgram
    m_insns: tuple[tuple[Any, ...], ...]
    v_insns: tuple[tuple[Any, ...], ...]
    delta_insns: tuple[tuple[Any, ...], ...]

    def step(
        self,
        g: list[float],
        x: list[float],
        m: list[float],
        v: list[float],
        prev_g: list[float],
        prev_x: list[float],
        t: float,
        lr: float,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        dim = len(x)
        if len(g) != dim or len(m) != dim or len(v) != dim or len(prev_g) != dim or len(prev_x) != dim:
            raise ValidationError("input vector length mismatch")
        isf = _ISFINITE
        mav = _MAX_ABS
        for lbl, arr in (("g", g), ("x", x), ("m", m), ("v", v), ("prev_g", prev_g), ("prev_x", prev_x)):
            for val in arr:
                if not isf(val) or val > mav or val < -mav:
                    raise DivergenceError(f"non-finite/overflow {lbl}: {val!r}")
        if not isf(t) or t > mav or t < -mav:
            raise DivergenceError(f"non-finite/overflow t: {t!r}")
        if not isf(lr) or lr > mav or lr < -mav:
            raise DivergenceError(f"non-finite/overflow lr: {lr!r}")
        if dim == 0:
            gn = math.sqrt(EPS)
            xn = gn
        else:
            gs = 0.0
            for u in g:
                gs += u * u
            xs = 0.0
            for u in x:
                xs += u * u
            gn = math.sqrt(gs / dim + EPS)
            xn = math.sqrt(xs / dim + EPS)
        env: dict[str, float | list[float]] = {
            "g": g, "x": x, "m": m, "v": v, "prev_g": prev_g, "prev_x": prev_x, "t": t, "lr": lr, "gn": gn, "xn": xn,
        }
        new_m_raw = _exec_compiled_expr(self.m_insns, env, dim)
        new_m = new_m_raw if isinstance(new_m_raw, list) else [new_m_raw] * dim
        new_v_raw = _exec_compiled_expr(self.v_insns, env, dim)
        new_v = new_v_raw if isinstance(new_v_raw, list) else [new_v_raw] * dim
        for val in new_m:
            if not isf(val) or val > mav or val < -mav:
                raise DivergenceError(f"non-finite/overflow new_m: {val!r}")
        for val in new_v:
            if not isf(val) or val > mav or val < -mav:
                raise DivergenceError(f"non-finite/overflow new_v: {val!r}")
        env["m"] = new_m
        env["v"] = new_v
        delta_raw = _exec_compiled_expr(self.delta_insns, env, dim)
        delta = delta_raw if isinstance(delta_raw, list) else [delta_raw] * dim
        new_x: list[float] = []
        for i in range(dim):
            dv = delta[i]
            if not isf(dv) or dv > mav or dv < -mav:
                raise DivergenceError(f"non-finite/overflow delta: {dv!r}")
            nx = x[i] - lr * dv
            if not isf(nx) or nx > mav or nx < -mav:
                raise DivergenceError(f"non-finite/overflow new_x: {nx!r}")
            new_x.append(nx)
        return new_x, new_m, new_v, delta


def compile_program_ref(prog: IRProgram) -> CompiledIRProgram:
    """Validate once and compile an immutable `IRProgram` for fast zero-drift repeated rollouts."""
    prog.validate()
    return CompiledIRProgram(
        program=prog,
        m_insns=_compile_expr(prog.m_expr),
        v_insns=_compile_expr(prog.v_expr),
        delta_insns=_compile_expr(prog.delta_expr),
    )
