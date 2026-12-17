"""Compiled AlgIR register-machine bytecode and hardware-adaptive execution backends.

Supports five named execution modes with identical semantics to reference `eval_ir_node`:
- `reference_ast`: Original recursive AST interpreter (`ir.eval_ir_node`) for audit baselines.
- `pure_python`: Flat register-machine pure Python float VM (zero NumPy dispatch overhead).
- `compiled_numpy`: Flat NumPy float64 register VM with fused norm/overflow checks.
- `native_c`: Portable ISO C99 VM (`_algir_native` CPython buffer ext OR `_algir_core` ctypes CDLL),
  releasing the GIL on every call.
- `torch_gpu`: Lazy PyTorch CUDA/MPS backend for large-dimension batches, failing over cleanly to CPU.
"""

from __future__ import annotations

import ctypes
import functools
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .ir import (
    ALL_OPS,
    BINARY_ELEMENTWISE_OPS,
    EPS,
    MAX_ABS_VALUE,
    REDUCTION_BINARY_OPS,
    REDUCTION_UNARY_OPS,
    TERNARY_OPS,
    UNARY_ELEMENTWISE_OPS,
    AlgIRProgram,
    CandidateDivergenceError,
    IRNode,
    IRType,
    IRValidationError,
    OptimizerState,
    eval_ir_node,
)

# Register indices fixed by C99 ABI (`algir_core.c`)
REG_G = 0
REG_X = 1
REG_M = 2
REG_V = 3
REG_PREV_G = 4
REG_PREV_X = 5
REG_T = 6
REG_LR = 7
REG_GN = 8
REG_XN = 9
NUM_FIXED_REGS = 10

_VAR_TO_REG: dict[str, tuple[int, bool]] = {
    "g": (REG_G, True),
    "x": (REG_X, True),
    "m": (REG_M, True),
    "v": (REG_V, True),
    "prev_g": (REG_PREV_G, True),
    "prev_x": (REG_PREV_X, True),
    "t": (REG_T, False),
    "lr": (REG_LR, False),
    "gn": (REG_GN, False),
    "xn": (REG_XN, False),
}

OP_TO_CODE: dict[str, int] = {
    "const": 1,
    "neg": 2,
    "abs": 3,
    "sign": 4,
    "sqrt_abs": 5,
    "rsqrt_safe": 6,
    "square": 7,
    "tanh": 8,
    "softsign": 9,
    "log1p_abs": 10,
    "clip_unit": 11,
    "exp_neg": 12,
    "rms_norm": 13,
    "mean_abs": 14,
    "max_abs": 15,
    "mean_dot": 16,
    "add": 17,
    "sub": 18,
    "mul": 19,
    "div_pos": 20,
    "max": 21,
    "min": 22,
    "clip_sym": 23,
    "lerp": 24,
}

# Little/native 32-byte packed instruction matching AlgInstr in algir_core.c
_INSTR_STRUCT = struct.Struct("=BBBBiiiiId")


@dataclass(frozen=True)
class BytecodeInstr:
    op_code: int
    op_name: str
    out_reg: int
    out_is_vec: bool
    a_reg: int
    a_is_vec: bool
    b_reg: int
    b_is_vec: bool
    c_reg: int
    imm: float


@dataclass(frozen=True)
class CompiledAlgIR:
    """Flat, immutable register-machine representation of an AlgIRProgram."""

    program: AlgIRProgram
    structural_hash: str
    instrs: tuple[BytecodeInstr, ...]
    code_bytes: bytes
    n_m: int
    n_v: int
    n_d: int
    m_reg: int
    v_reg: int
    d_reg: int
    m_is_vec: bool
    v_is_vec: bool
    d_is_vec: bool
    n_regs: int
    uses_gn: bool = True
    uses_xn: bool = True


def _compile_expr(node: IRNode, next_reg: list[int], out: list[BytecodeInstr]) -> tuple[int, bool]:
    if node.op == "var":
        reg, is_vec = _VAR_TO_REG[str(node.name)]
        return reg, is_vec

    if node.op == "const":
        reg = next_reg[0]
        next_reg[0] += 1
        out.append(
            BytecodeInstr(
                op_code=OP_TO_CODE["const"],
                op_name="const",
                out_reg=reg,
                out_is_vec=False,
                a_reg=-1,
                a_is_vec=False,
                b_reg=-1,
                b_is_vec=False,
                c_reg=-1,
                imm=float(node.value if node.value is not None else 0.0),
            )
        )
        return reg, False

    if node.op not in ALL_OPS:
        raise IRValidationError(f"Unsupported op during compile: {node.op!r}")

    arg_refs = [_compile_expr(arg, next_reg, out) for arg in node.args]
    reg = next_reg[0]
    next_reg[0] += 1
    out_is_vec = node.ir_type == IRType.VEC
    a_reg, a_vec = arg_refs[0]
    b_reg, b_vec = arg_refs[1] if len(arg_refs) >= 2 else (-1, False)
    c_reg, _ = arg_refs[2] if len(arg_refs) >= 3 else (-1, False)
    out.append(
        BytecodeInstr(
            op_code=OP_TO_CODE[node.op],
            op_name=node.op,
            out_reg=reg,
            out_is_vec=out_is_vec,
            a_reg=a_reg,
            a_is_vec=a_vec,
            b_reg=b_reg,
            b_is_vec=b_vec,
            c_reg=c_reg,
            imm=0.0,
        )
    )
    return reg, out_is_vec


def compile_program(program: AlgIRProgram) -> CompiledAlgIR:
    """Compile an AlgIRProgram to cached register bytecode + C99 packed bytes."""
    return _compile_triad(program.m_expr, program.v_expr, program.delta_expr)


@functools.lru_cache(maxsize=4096)
def _compile_triad(m_expr: IRNode, v_expr: IRNode, delta_expr: IRNode) -> CompiledAlgIR:
    prog_view = AlgIRProgram(m_expr=m_expr, v_expr=v_expr, delta_expr=delta_expr, name="compiled")
    instrs: list[BytecodeInstr] = []
    # Reserve fixed input registers 0..9; intermediate temps allocate from 10 upwards.
    next_reg = [NUM_FIXED_REGS]
    m_reg, m_is_vec = _compile_expr(m_expr, next_reg, instrs)
    n_m = len(instrs)

    v_reg, v_is_vec = _compile_expr(v_expr, next_reg, instrs)
    n_v = len(instrs) - n_m

    d_reg, d_is_vec = _compile_expr(delta_expr, next_reg, instrs)
    n_d = len(instrs) - n_m - n_v

    packed = bytearray(len(instrs) * _INSTR_STRUCT.size)
    offset = 0
    for ins in instrs:
        _INSTR_STRUCT.pack_into(
            packed,
            offset,
            ins.op_code,
            1 if ins.out_is_vec else 0,
            1 if ins.a_is_vec else 0,
            1 if ins.b_is_vec else 0,
            ins.out_reg,
            ins.a_reg,
            ins.b_reg,
            ins.c_reg,
            0,
            ins.imm,
        )
        offset += _INSTR_STRUCT.size

    used_regs = {m_reg, v_reg, d_reg}
    for ins in instrs:
        used_regs.update((ins.a_reg, ins.b_reg, ins.c_reg))

    return CompiledAlgIR(
        program=prog_view,
        structural_hash=prog_view.structural_hash(),
        instrs=tuple(instrs),
        code_bytes=bytes(packed),
        n_m=n_m,
        n_v=n_v,
        n_d=n_d,
        m_reg=m_reg,
        v_reg=v_reg,
        d_reg=d_reg,
        m_is_vec=m_is_vec,
        v_is_vec=v_is_vec,
        d_is_vec=d_is_vec,
        n_regs=next_reg[0],
        uses_gn=REG_GN in used_regs,
        uses_xn=REG_XN in used_regs,
    )


# ---------------------------------------------------------------------------
# Native C loading (CPython extension preferred, ctypes CDLL portable fallback)
# ---------------------------------------------------------------------------
_NATIVE_EXT_LOADED: Optional[Any] = None
_CTYPES_CORE_LIB: Optional[Any] = None
_CTYPES_PROBE_DONE = False
_CODE_PTR_CACHE: dict[str, tuple[Any, int]] = {}


def _get_cached_code_ptr(compiled: CompiledAlgIR) -> int:
    entry = _CODE_PTR_CACHE.get(compiled.structural_hash)
    if entry is not None:
        return entry[1]
    buf = ctypes.create_string_buffer(compiled.code_bytes)
    addr = ctypes.addressof(buf)
    if len(_CODE_PTR_CACHE) >= 4096:
        _CODE_PTR_CACHE.clear()
    _CODE_PTR_CACHE[compiled.structural_hash] = (buf, addr)
    return addr


def _get_native_provider() -> tuple[str, Any]:
    global _NATIVE_EXT_LOADED, _CTYPES_CORE_LIB, _CTYPES_PROBE_DONE
    if _NATIVE_EXT_LOADED is not None:
        return "cpython_ext", _NATIVE_EXT_LOADED
    if _CTYPES_CORE_LIB is not None:
        return "ctypes_cdll", _CTYPES_CORE_LIB
    if _CTYPES_PROBE_DONE:
        return "none", None

    _CTYPES_PROBE_DONE = True
    try:
        from . import _algir_native  # type: ignore

        if _algir_native.kernel_info().get("instr_bytes") == _INSTR_STRUCT.size:
            _NATIVE_EXT_LOADED = _algir_native
            return "cpython_ext", _NATIVE_EXT_LOADED
    except Exception:
        pass

    try:
        import _algir_native as _algir_native_top  # type: ignore

        if _algir_native_top.kernel_info().get("instr_bytes") == _INSTR_STRUCT.size:
            _NATIVE_EXT_LOADED = _algir_native_top
            return "cpython_ext", _NATIVE_EXT_LOADED
    except Exception:
        pass

    native_dir = Path(__file__).resolve().parent / "_native"
    for fname in ("_algir_core.so", "_algir_core.dll", "_algir_core.dylib"):
        candidate = native_dir / fname
        if not candidate.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(candidate))
            lib.amde_algir_instr_bytes.restype = ctypes.c_int
            lib.amde_algir_instr_bytes.argtypes = []
            if int(lib.amde_algir_instr_bytes()) != _INSTR_STRUCT.size:
                continue
            fn = lib.amde_algir_step
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_void_p,  # code_ptr
                ctypes.c_int64,   # n_m
                ctypes.c_int64,   # n_v
                ctypes.c_int64,   # n_d
                ctypes.c_int32,   # m_reg
                ctypes.c_int32,   # v_reg
                ctypes.c_int32,   # d_reg
                ctypes.c_int32,   # m_is_vec
                ctypes.c_int32,   # v_is_vec
                ctypes.c_int32,   # d_is_vec
                ctypes.c_int32,   # n_regs
                ctypes.c_int64,   # dim
                ctypes.c_void_p,  # g
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # m
                ctypes.c_void_p,  # v
                ctypes.c_void_p,  # pg
                ctypes.c_void_p,  # px
                ctypes.c_double,  # t_val
                ctypes.c_double,  # lr_val
                ctypes.c_void_p,  # ox
                ctypes.c_void_p,  # om
                ctypes.c_void_p,  # ov
                ctypes.c_void_p,  # od
            ]
            if hasattr(lib, "amde_c99_sanitize_clip_f64"):
                fn_sc = lib.amde_c99_sanitize_clip_f64
                fn_sc.restype = ctypes.c_int
                fn_sc.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.c_size_t),
                ]
            _CTYPES_CORE_LIB = lib
            return "ctypes_cdll", _CTYPES_CORE_LIB
        except Exception:
            continue
    return "none", None


def native_backend_info() -> dict[str, Any]:
    kind, provider = _get_native_provider()
    return {
        "available": kind != "none",
        "provider": kind,
        "instr_bytes": _INSTR_STRUCT.size,
        "gil_released": kind in ("cpython_ext", "ctypes_cdll"),
    }


# ---------------------------------------------------------------------------
# Helpers for fast checked float validation
# ---------------------------------------------------------------------------
def _check_scalar(val: float, where: str) -> float:
    if not math.isfinite(val) or abs(val) > MAX_ABS_VALUE:
        raise CandidateDivergenceError(f"Non-finite or overflowing scalar in {where}: {val}")
    return val


def _check_array_fast(arr: np.ndarray, where: str) -> np.ndarray:
    # Fast finite + overflow check: sum-of-squares dot product avoids allocating abs() + max()
    # when the vector is well inside normal magnitude ranges.
    dot_sq = float(np.dot(arr, arr)) if arr.ndim == 1 else float(np.sum(arr * arr))
    if not math.isfinite(dot_sq) or dot_sq > (MAX_ABS_VALUE * MAX_ABS_VALUE):
        if not np.all(np.isfinite(arr)):
            raise CandidateDivergenceError(f"Non-finite array in {where}")
        if arr.size and float(np.max(np.abs(arr))) > MAX_ABS_VALUE:
            raise CandidateDivergenceError(f"Overflow magnitude in {where}")
    return arr


# ---------------------------------------------------------------------------
# Backend 1: Reference AST Interpreter (`ir.eval_ir_node`)
# ---------------------------------------------------------------------------
def step_reference_ast(
    program: AlgIRProgram,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    g_arr = np.asarray(g, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    _check_array_fast(g_arr, "grad_input")
    _check_array_fast(x_arr, "param_input")

    gn = math.sqrt(float(np.mean(g_arr * g_arr)) + EPS)
    xn = math.sqrt(float(np.mean(x_arr * x_arr)) + EPS)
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
    new_m = np.array(np.broadcast_to(eval_ir_node(program.m_expr, env), x_arr.shape), dtype=np.float64, copy=True)
    new_v = np.array(np.broadcast_to(eval_ir_node(program.v_expr, env), x_arr.shape), dtype=np.float64, copy=True)
    _check_array_fast(new_m, "new_m")
    _check_array_fast(new_v, "new_v")
    env["m"] = new_m
    env["v"] = new_v
    delta = np.array(np.broadcast_to(eval_ir_node(program.delta_expr, env), x_arr.shape), dtype=np.float64, copy=True)
    _check_array_fast(delta, "delta")
    new_x = x_arr - float(lr) * delta
    _check_array_fast(new_x, "new_x")
    return (
        new_x,
        OptimizerState(m=new_m, v=new_v, prev_g=g_arr.copy(), prev_x=x_arr.copy(), t=state.t + 1),
        delta,
    )


# ---------------------------------------------------------------------------
# Backend 2: Pure Python Bytecode VM (Zero NumPy dispatch overhead)
# ---------------------------------------------------------------------------
def _py_exec_slice(instrs: Sequence[BytecodeInstr], dim: int, regs: list[Any]) -> None:
    max_abs = MAX_ABS_VALUE
    eps = EPS
    isfinite = math.isfinite
    fabs = math.fabs
    sqrt = math.sqrt
    tanh = math.tanh
    log1p = math.log1p
    exp = math.exp
    np_add_reduce = np.add.reduce
    np_asarray = np.asarray
    np_abs = np.abs

    for ins in instrs:
        op = ins.op_name
        if op == "const":
            regs[ins.out_reg] = _check_scalar(ins.imm, op)
            continue

        if op in REDUCTION_UNARY_OPS:
            if op == "max_abs":
                val = max((fabs(v) for v in regs[ins.a_reg]), default=0.0)
            else:
                u_arr = np_asarray(regs[ins.a_reg], dtype=np.float64)
                if op == "rms_norm":
                    val = sqrt(float(np_add_reduce(u_arr * u_arr) / dim) + eps)
                else:  # mean_abs
                    val = float(np_add_reduce(np_abs(u_arr)) / dim)
            regs[ins.out_reg] = _check_scalar(val, op)
            continue

        if op == "mean_dot":
            a_arr = np_asarray(regs[ins.a_reg], dtype=np.float64)
            b_arr = np_asarray(regs[ins.b_reg], dtype=np.float64)
            val = float(np_add_reduce(a_arr * b_arr) / dim)
            regs[ins.out_reg] = _check_scalar(val, op)
            continue

        if op in UNARY_ELEMENTWISE_OPS:
            u = regs[ins.a_reg]
            if not ins.out_is_vec:
                uv = float(u)
                if op == "neg":
                    r = -uv
                elif op == "abs":
                    r = fabs(uv)
                elif op == "sign":
                    r = 1.0 if uv > 0.0 else (-1.0 if uv < 0.0 else 0.0)
                elif op == "sqrt_abs":
                    r = sqrt(fabs(uv))
                elif op == "rsqrt_safe":
                    r = 1.0 / sqrt(fabs(uv) + eps)
                elif op == "square":
                    uc = -1e6 if uv < -1e6 else (1e6 if uv > 1e6 else uv)
                    r = uc * uc
                elif op == "tanh":
                    r = tanh(uv)
                elif op == "softsign":
                    r = uv / (1.0 + fabs(uv))
                elif op == "log1p_abs":
                    r = log1p(fabs(uv))
                elif op == "clip_unit":
                    r = -1.0 if uv < -1.0 else (1.0 if uv > 1.0 else uv)
                else:  # exp_neg
                    r = exp(-min(fabs(uv), 80.0))
                regs[ins.out_reg] = _check_scalar(r, op)
            elif op == "tanh":
                # Match reference AST `np.tanh` SIMD rounding bit-for-bit on vectors.
                res_arr = np.tanh(np.asarray(u, dtype=np.float64))
                _check_array_fast(res_arr, op)
                regs[ins.out_reg] = res_arr.tolist()
            else:
                out = [0.0] * dim
                for i, uv in enumerate(u):
                    if op == "neg":
                        r = -uv
                    elif op == "abs":
                        r = fabs(uv)
                    elif op == "sign":
                        if not isfinite(uv):
                            raise CandidateDivergenceError("Non-finite in sign")
                        r = 1.0 if uv > 0.0 else (-1.0 if uv < 0.0 else 0.0)
                    elif op == "sqrt_abs":
                        r = sqrt(fabs(uv))
                    elif op == "rsqrt_safe":
                        r = 1.0 / sqrt(fabs(uv) + eps)
                    elif op == "square":
                        uc = -1e6 if uv < -1e6 else (1e6 if uv > 1e6 else uv)
                        r = uc * uc
                    elif op == "tanh":
                        r = tanh(uv)
                    elif op == "softsign":
                        r = uv / (1.0 + fabs(uv))
                    elif op == "log1p_abs":
                        r = log1p(fabs(uv))
                    elif op == "clip_unit":
                        if not isfinite(uv):
                            raise CandidateDivergenceError("Non-finite in clip_unit")
                        r = -1.0 if uv < -1.0 else (1.0 if uv > 1.0 else uv)
                    else:  # exp_neg
                        au = fabs(uv)
                        if not isfinite(au):
                            raise CandidateDivergenceError("Non-finite in exp_neg")
                        r = exp(-(80.0 if au > 80.0 else au))
                    if not isfinite(r) or fabs(r) > max_abs:
                        raise CandidateDivergenceError(f"Overflow/non-finite in {op}")
                    out[i] = r
                regs[ins.out_reg] = out
            continue

        if op == "lerp":
            w_raw = float(regs[ins.c_reg])
            if not isfinite(w_raw):
                raise CandidateDivergenceError("Non-finite weight in lerp")
            w = 0.0 if w_raw < 0.0 else (1.0 if w_raw > 1.0 else w_raw)
            omw = 1.0 - w
            a = regs[ins.a_reg]
            b = regs[ins.b_reg]
            if not ins.out_is_vec:
                regs[ins.out_reg] = _check_scalar(omw * float(a) + w * float(b), op)
            else:
                out = [0.0] * dim
                av_const = 0.0 if ins.a_is_vec else float(a)
                bv_const = 0.0 if ins.b_is_vec else float(b)
                for i in range(dim):
                    r = omw * (a[i] if ins.a_is_vec else av_const) + w * (b[i] if ins.b_is_vec else bv_const)
                    if not isfinite(r) or fabs(r) > max_abs:
                        raise CandidateDivergenceError("Overflow/non-finite in lerp")
                    out[i] = r
                regs[ins.out_reg] = out
            continue

        # Binary ops
        a = regs[ins.a_reg]
        b = regs[ins.b_reg]
        if not ins.out_is_vec:
            av = float(a)
            bv = float(b)
            if op == "add":
                r = av + bv
            elif op == "sub":
                r = av - bv
            elif op == "mul":
                r = av * bv
            elif op == "div_pos":
                r = av / (fabs(bv) + eps)
            elif op == "max":
                if not isfinite(av) or not isfinite(bv):
                    raise CandidateDivergenceError("Non-finite in max")
                r = av if av > bv else bv
            elif op == "min":
                if not isfinite(av) or not isfinite(bv):
                    raise CandidateDivergenceError("Non-finite in min")
                r = av if av < bv else bv
            else:  # clip_sym
                bound = fabs(bv) + eps
                if not isfinite(av) or not isfinite(bound):
                    raise CandidateDivergenceError("Non-finite in clip_sym")
                r = -bound if av < -bound else (bound if av > bound else av)
            regs[ins.out_reg] = _check_scalar(r, op)
        else:
            out = [0.0] * dim
            av_c = 0.0 if ins.a_is_vec else float(a)
            bv_c = 0.0 if ins.b_is_vec else float(b)
            for i in range(dim):
                av = a[i] if ins.a_is_vec else av_c
                bv = b[i] if ins.b_is_vec else bv_c
                if op == "add":
                    r = av + bv
                elif op == "sub":
                    r = av - bv
                elif op == "mul":
                    r = av * bv
                elif op == "div_pos":
                    r = av / (fabs(bv) + eps)
                elif op == "max":
                    if not isfinite(av) or not isfinite(bv):
                        raise CandidateDivergenceError("Non-finite in max")
                    r = av if av > bv else bv
                elif op == "min":
                    if not isfinite(av) or not isfinite(bv):
                        raise CandidateDivergenceError("Non-finite in min")
                    r = av if av < bv else bv
                else:  # clip_sym
                    bound = fabs(bv) + eps
                    if not isfinite(av) or not isfinite(bound):
                        raise CandidateDivergenceError("Non-finite in clip_sym")
                    r = -bound if av < -bound else (bound if av > bound else av)
                if not isfinite(r) or fabs(r) > max_abs:
                    raise CandidateDivergenceError(f"Overflow/non-finite in {op}")
                out[i] = r
            regs[ins.out_reg] = out


def step_pure_python(
    compiled: CompiledAlgIR,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    g_arr = np.asarray(g, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    g_list = g_arr.ravel().tolist()
    x_list = x_arr.ravel().tolist()
    dim = len(x_list)
    for gv, xv in zip(g_list, x_list):
        if not math.isfinite(gv) or abs(gv) > MAX_ABS_VALUE:
            raise CandidateDivergenceError("Non-finite/overflow grad_input")
        if not math.isfinite(xv) or abs(xv) > MAX_ABS_VALUE:
            raise CandidateDivergenceError("Non-finite/overflow param_input")

    regs: list[Any] = [None] * compiled.n_regs
    regs[REG_G] = g_list
    regs[REG_X] = x_list
    regs[REG_M] = state.m.ravel().tolist()
    regs[REG_V] = state.v.ravel().tolist()
    regs[REG_PREV_G] = state.prev_g.ravel().tolist()
    regs[REG_PREV_X] = state.prev_x.ravel().tolist()
    regs[REG_T] = float(state.t)
    regs[REG_LR] = float(lr)
    regs[REG_GN] = math.sqrt(float(np.add.reduce(g_arr * g_arr) / dim) + EPS) if (compiled.uses_gn and g_arr.ndim == 1) else (float(np.sqrt(np.mean(g_arr * g_arr) + EPS)) if compiled.uses_gn else 0.0)
    regs[REG_XN] = math.sqrt(float(np.add.reduce(x_arr * x_arr) / dim) + EPS) if (compiled.uses_xn and x_arr.ndim == 1) else (float(np.sqrt(np.mean(x_arr * x_arr) + EPS)) if compiled.uses_xn else 0.0)

    n_m = compiled.n_m
    n_v = compiled.n_v
    _py_exec_slice(compiled.instrs[:n_m], dim, regs)
    m_raw = regs[compiled.m_reg]
    new_m_list = list(m_raw) if compiled.m_is_vec else [float(m_raw)] * dim

    _py_exec_slice(compiled.instrs[n_m : n_m + n_v], dim, regs)
    v_raw = regs[compiled.v_reg]
    new_v_list = list(v_raw) if compiled.v_is_vec else [float(v_raw)] * dim

    regs[REG_M] = new_m_list
    regs[REG_V] = new_v_list
    _py_exec_slice(compiled.instrs[n_m + n_v :], dim, regs)
    d_raw = regs[compiled.d_reg]
    delta_list = list(d_raw) if compiled.d_is_vec else [float(d_raw)] * dim

    lr_f = float(lr)
    new_x_list = [0.0] * dim
    for i, (xv, dv) in enumerate(zip(x_list, delta_list)):
        nx = xv - lr_f * dv
        if not math.isfinite(nx) or abs(nx) > MAX_ABS_VALUE:
            raise CandidateDivergenceError("Overflow/non-finite new_x")
        new_x_list[i] = nx

    shape = x_arr.shape
    new_m = np.array(new_m_list, dtype=np.float64).reshape(shape)
    new_v = np.array(new_v_list, dtype=np.float64).reshape(shape)
    new_x = np.array(new_x_list, dtype=np.float64).reshape(shape)
    delta = np.array(delta_list, dtype=np.float64).reshape(shape)
    return (
        new_x,
        OptimizerState(m=new_m, v=new_v, prev_g=g_arr.copy(), prev_x=x_arr.copy(), t=state.t + 1),
        delta,
    )


# ---------------------------------------------------------------------------
# Backend 3: Compiled NumPy Bytecode VM
# ---------------------------------------------------------------------------
def _np_exec_slice(instrs: Sequence[BytecodeInstr], regs: list[Any]) -> None:
    for ins in instrs:
        op = ins.op_name
        if op == "const":
            regs[ins.out_reg] = _check_scalar(ins.imm, op)
            continue

        a = regs[ins.a_reg]
        if op in REDUCTION_UNARY_OPS:
            u = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
            if op == "rms_norm":
                sq = float(np.add.reduce(u * u) / u.size) if u.ndim == 1 else float(np.mean(u * u))
                val = math.sqrt(sq + EPS)
            elif op == "mean_abs":
                val = float(np.add.reduce(np.abs(u)) / u.size) if u.ndim == 1 else float(np.mean(np.abs(u)))
            else:  # max_abs
                val = float(np.max(np.abs(u))) if u.size else 0.0
            regs[ins.out_reg] = _check_scalar(val, op)
            continue

        if op == "mean_dot":
            b = regs[ins.b_reg]
            aa = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
            bb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
            val = float(np.add.reduce(aa * bb) / aa.size) if (aa.ndim == 1 and bb.ndim == 1) else float(np.mean(aa * bb))
            regs[ins.out_reg] = _check_scalar(val, op)
            continue

        if op in UNARY_ELEMENTWISE_OPS:
            is_vec = isinstance(a, np.ndarray)
            if op == "neg":
                res = -a
            elif op == "abs":
                res = np.abs(a) if is_vec else abs(a)
            elif op == "sign":
                res = np.sign(a) if is_vec else (1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0))
            elif op == "sqrt_abs":
                res = np.sqrt(np.abs(a)) if is_vec else math.sqrt(abs(a))
            elif op == "rsqrt_safe":
                res = (1.0 / np.sqrt(np.abs(a) + EPS)) if is_vec else (1.0 / math.sqrt(abs(a) + EPS))
            elif op == "square":
                if is_vec:
                    c = np.clip(a, -1e6, 1e6)
                    res = c * c
                else:
                    uc = -1e6 if a < -1e6 else (1e6 if a > 1e6 else float(a))
                    res = uc * uc
            elif op == "tanh":
                res = np.tanh(a) if is_vec else math.tanh(a)
            elif op == "softsign":
                res = (a / (1.0 + np.abs(a))) if is_vec else (a / (1.0 + abs(a)))
            elif op == "log1p_abs":
                res = np.log1p(np.abs(a)) if is_vec else math.log1p(abs(a))
            elif op == "clip_unit":
                res = np.clip(a, -1.0, 1.0) if is_vec else max(-1.0, min(1.0, float(a)))
            else:  # exp_neg
                res = np.exp(-np.minimum(np.abs(a), 80.0)) if is_vec else math.exp(-min(abs(float(a)), 80.0))
            regs[ins.out_reg] = _check_array_fast(res, op) if isinstance(res, np.ndarray) else _check_scalar(float(res), op)
            continue

        b = regs[ins.b_reg]
        if op == "lerp":
            w_raw = float(regs[ins.c_reg])
            if not math.isfinite(w_raw):
                raise CandidateDivergenceError("Non-finite weight in lerp")
            w = 0.0 if w_raw < 0.0 else (1.0 if w_raw > 1.0 else w_raw)
            res = (1.0 - w) * a + w * b
            regs[ins.out_reg] = _check_array_fast(res, op) if isinstance(res, np.ndarray) else _check_scalar(float(res), op)
            continue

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
        else:  # clip_sym
            bound = (np.abs(b) if isinstance(b, np.ndarray) else abs(b)) + EPS
            res = np.clip(a, -bound, bound) if (isinstance(a, np.ndarray) or isinstance(bound, np.ndarray)) else max(-bound, min(bound, a))
        regs[ins.out_reg] = _check_array_fast(res, op) if isinstance(res, np.ndarray) else _check_scalar(float(res), op)


def _to_target_array(val: Any, shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(val, np.ndarray) and val.shape == shape:
        return np.array(val, dtype=np.float64, copy=True)
    if isinstance(val, np.ndarray):
        return np.array(np.broadcast_to(val, shape), dtype=np.float64, copy=True)
    return np.full(shape, float(val), dtype=np.float64)


def step_compiled_numpy(
    compiled: CompiledAlgIR,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    g_arr = np.asarray(g, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    _check_array_fast(g_arr, "grad_input")
    _check_array_fast(x_arr, "param_input")

    regs: list[Any] = [None] * compiled.n_regs
    regs[REG_G] = g_arr
    regs[REG_X] = x_arr
    regs[REG_M] = state.m
    regs[REG_V] = state.v
    regs[REG_PREV_G] = state.prev_g
    regs[REG_PREV_X] = state.prev_x
    regs[REG_T] = float(state.t)
    regs[REG_LR] = float(lr)
    regs[REG_GN] = math.sqrt(float(np.add.reduce(g_arr * g_arr) / g_arr.size) + EPS) if (compiled.uses_gn and g_arr.ndim == 1) else (float(np.sqrt(np.mean(g_arr * g_arr) + EPS)) if compiled.uses_gn else 0.0)
    regs[REG_XN] = math.sqrt(float(np.add.reduce(x_arr * x_arr) / x_arr.size) + EPS) if (compiled.uses_xn and x_arr.ndim == 1) else (float(np.sqrt(np.mean(x_arr * x_arr) + EPS)) if compiled.uses_xn else 0.0)

    n_m = compiled.n_m
    n_v = compiled.n_v
    _np_exec_slice(compiled.instrs[:n_m], regs)
    new_m = _to_target_array(regs[compiled.m_reg], x_arr.shape)
    _check_array_fast(new_m, "new_m")

    _np_exec_slice(compiled.instrs[n_m : n_m + n_v], regs)
    new_v = _to_target_array(regs[compiled.v_reg], x_arr.shape)
    _check_array_fast(new_v, "new_v")

    regs[REG_M] = new_m
    regs[REG_V] = new_v
    _np_exec_slice(compiled.instrs[n_m + n_v :], regs)
    delta = _to_target_array(regs[compiled.d_reg], x_arr.shape)
    _check_array_fast(delta, "delta")

    new_x = x_arr - float(lr) * delta
    _check_array_fast(new_x, "new_x")
    return (
        new_x,
        OptimizerState(m=new_m, v=new_v, prev_g=g_arr.copy(), prev_x=x_arr.copy(), t=state.t + 1),
        delta,
    )


# ---------------------------------------------------------------------------
# Backend 4: Portable ISO C99 Native Kernel (GIL-released)
# ---------------------------------------------------------------------------
_NATIVE_DOUBLE_ALIGN = ctypes.alignment(ctypes.c_double)


def _validate_and_linearize_native_c_array(
    arr: Any,
    name: str,
    expected_shape: Optional[tuple[int, ...]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate native float64 1D/2D C-contiguous layout and return (array, 1D zero-copy view)."""
    if isinstance(arr, np.ndarray):
        np_arr = arr
    elif isinstance(arr, (list, tuple)):
        np_arr = np.asarray(arr, dtype=np.float64)
    else:
        np_arr = np.asarray(arr)

    if np_arr.ndim not in (1, 2):
        raise ValueError(
            f"Native C kernel '{name}' requires 1D or C-contiguous 2D float64 array, got ndim={np_arr.ndim}"
        )
    if np_arr.size <= 0 or any(int(s) <= 0 for s in np_arr.shape):
        raise ValueError(f"Native C kernel '{name}' requires non-empty positive shape, got {np_arr.shape}")

    native_bo = "<" if sys.byteorder == "little" else ">"
    if np_arr.dtype != np.dtype(np.float64) or np_arr.dtype.byteorder not in ("=", "|", native_bo):
        raise ValueError(
            f"Native C kernel '{name}' requires native-endian float64 dtype, got {np_arr.dtype!r}"
        )
    if not np_arr.flags["C_CONTIGUOUS"]:
        raise ValueError(
            f"Native C kernel '{name}' requires C-contiguous layout (Fortran/strided arrays are rejected)"
        )
    if (int(np_arr.ctypes.data) % _NATIVE_DOUBLE_ALIGN) != 0:
        raise ValueError(
            f"Native C kernel '{name}' requires {_NATIVE_DOUBLE_ALIGN}-byte aligned float64 buffer for '{name}'"
        )
    if expected_shape is not None and np_arr.shape != expected_shape:
        raise ValueError(
            f"Native C kernel '{name}' shape {np_arr.shape} does not match expected {expected_shape}"
        )

    linear = np_arr.reshape(-1)
    if linear.ndim != 1 or not linear.flags["C_CONTIGUOUS"] or int(linear.ctypes.data) != int(np_arr.ctypes.data):
        raise ValueError(f"Native C kernel '{name}' could not obtain zero-copy 1D contiguous view")
    return np_arr, linear


def step_native_c(
    compiled: CompiledAlgIR,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    kind, provider = _get_native_provider()
    if kind == "none":
        raise RuntimeError("Native C kernel is not compiled/available on this host")

    g_arr, g_1d = _validate_and_linearize_native_c_array(g, "g")
    shape = g_arr.shape
    x_arr, x_1d = _validate_and_linearize_native_c_array(x, "x", expected_shape=shape)
    _, m_1d = _validate_and_linearize_native_c_array(state.m, "m", expected_shape=shape)
    _, v_1d = _validate_and_linearize_native_c_array(state.v, "v", expected_shape=shape)
    _, pg_1d = _validate_and_linearize_native_c_array(state.prev_g, "prev_g", expected_shape=shape)
    _, px_1d = _validate_and_linearize_native_c_array(state.prev_x, "prev_x", expected_shape=shape)

    total_elems = int(x_1d.size)
    out_x_1d = np.empty(total_elems, dtype=np.float64)
    out_m_1d = np.empty(total_elems, dtype=np.float64)
    out_v_1d = np.empty(total_elems, dtype=np.float64)
    out_delta_1d = np.empty(total_elems, dtype=np.float64)

    if kind == "cpython_ext":
        status = provider.step_compiled(
            compiled.code_bytes,
            compiled.n_m,
            compiled.n_v,
            compiled.n_d,
            compiled.m_reg,
            compiled.v_reg,
            compiled.d_reg,
            1 if compiled.m_is_vec else 0,
            1 if compiled.v_is_vec else 0,
            1 if compiled.d_is_vec else 0,
            compiled.n_regs,
            g_1d,
            x_1d,
            m_1d,
            v_1d,
            pg_1d,
            px_1d,
            float(state.t),
            float(lr),
            out_x_1d,
            out_m_1d,
            out_v_1d,
            out_delta_1d,
        )
    else:
        code_addr = _get_cached_code_ptr(compiled)
        status = provider.amde_algir_step(
            code_addr,
            compiled.n_m,
            compiled.n_v,
            compiled.n_d,
            compiled.m_reg,
            compiled.v_reg,
            compiled.d_reg,
            1 if compiled.m_is_vec else 0,
            1 if compiled.v_is_vec else 0,
            1 if compiled.d_is_vec else 0,
            compiled.n_regs,
            total_elems,
            g_1d.ctypes.data_as(ctypes.c_void_p),
            x_1d.ctypes.data_as(ctypes.c_void_p),
            m_1d.ctypes.data_as(ctypes.c_void_p),
            v_1d.ctypes.data_as(ctypes.c_void_p),
            pg_1d.ctypes.data_as(ctypes.c_void_p),
            px_1d.ctypes.data_as(ctypes.c_void_p),
            float(state.t),
            float(lr),
            out_x_1d.ctypes.data_as(ctypes.c_void_p),
            out_m_1d.ctypes.data_as(ctypes.c_void_p),
            out_v_1d.ctypes.data_as(ctypes.c_void_p),
            out_delta_1d.ctypes.data_as(ctypes.c_void_p),
        )

    if status == -1:
        raise ValueError("Invalid bytecode register or buffer layout in native C AlgIR kernel")
    if status == -2:
        raise CandidateDivergenceError("Non-finite or overflowing value in native C AlgIR kernel")
    if status == -3:
        raise MemoryError("Out of memory in native C AlgIR kernel")
    if status != 0:
        raise RuntimeError(f"Native C AlgIR kernel error status={status}")

    out_x = out_x_1d.reshape(shape)
    out_m = out_m_1d.reshape(shape)
    out_v = out_v_1d.reshape(shape)
    out_delta = out_delta_1d.reshape(shape)
    return (
        out_x,
        OptimizerState(m=out_m, v=out_v, prev_g=g_arr.copy(), prev_x=x_arr.copy(), t=state.t + 1),
        out_delta,
    )


def c99_sanitize_clip_f64(
    arr: np.ndarray,
    abs_limit: float = 3.4e38,
    clip_lo: float = -1e15,
    clip_hi: float = 1e15,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Single-pass ISO C99 sanitize & clip over float64 arrays via PEP 3118 or ctypes."""
    kind, provider = _get_native_provider()
    if kind == "none" or provider is None:
        raise RuntimeError("Native C99 kernel is not compiled/available on this host")

    arr_np = np.asarray(arr, dtype=np.float64)
    shape = arr_np.shape
    if arr_np.size == 0:
        out_empty = np.empty(shape, dtype=np.float64)
        prov_name = "c99_pep3118" if kind == "cpython_ext" else "c99_ctypes"
        return out_empty, {
            "nan_count": 0,
            "inf_count": 0,
            "clipped_count": 0,
            "provider": prov_name,
        }

    native_bo = "<" if sys.byteorder == "little" else ">"
    if not arr_np.flags["C_CONTIGUOUS"] or arr_np.dtype.byteorder not in ("=", "|", native_bo) or (int(arr_np.ctypes.data) % _NATIVE_DOUBLE_ALIGN) != 0:
        arr_np = np.ascontiguousarray(arr_np, dtype=np.float64)
        if (int(arr_np.ctypes.data) % _NATIVE_DOUBLE_ALIGN) != 0:
            arr_np = arr_np.copy()

    in_1d = arr_np.reshape(-1)
    n_elems = int(in_1d.size)
    out_1d = np.empty(n_elems, dtype=np.float64)

    if kind == "cpython_ext" and hasattr(provider, "sanitize_clip_f64"):
        nan_cnt, inf_cnt, clip_cnt = provider.sanitize_clip_f64(
            in_1d, out_1d, float(abs_limit), float(clip_lo), float(clip_hi)
        )
        return out_1d.reshape(shape), {
            "nan_count": int(nan_cnt),
            "inf_count": int(inf_cnt),
            "clipped_count": int(clip_cnt),
            "provider": "c99_pep3118",
        }

    ctypes_lib = provider if kind == "ctypes_cdll" else _CTYPES_CORE_LIB
    if ctypes_lib is None or not hasattr(ctypes_lib, "amde_c99_sanitize_clip_f64"):
        raise RuntimeError("C99 sanitize_clip_f64 symbol unavailable on native provider")

    nan_c = ctypes.c_size_t(0)
    inf_c = ctypes.c_size_t(0)
    clip_c = ctypes.c_size_t(0)
    rc = ctypes_lib.amde_c99_sanitize_clip_f64(
        in_1d.ctypes.data_as(ctypes.c_void_p),
        out_1d.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_size_t(n_elems),
        float(abs_limit),
        float(clip_lo),
        float(clip_hi),
        ctypes.byref(nan_c),
        ctypes.byref(inf_c),
        ctypes.byref(clip_c),
    )
    if rc != 0:
        raise ValueError(f"amde_c99_sanitize_clip_f64 rejected arguments (rc={rc})")
    return out_1d.reshape(shape), {
        "nan_count": int(nan_c.value),
        "inf_count": int(inf_c.value),
        "clipped_count": int(clip_c.value),
        "provider": "c99_ctypes",
    }


# ---------------------------------------------------------------------------
# Backend 5: Optional Lazy PyTorch GPU Backend (failover to CPU on OOM/unavail)
# ---------------------------------------------------------------------------
def _torch_eval_slice(instrs: Sequence[BytecodeInstr], regs: list[Any], torch_mod: Any, device: Any) -> None:
    for ins in instrs:
        op = ins.op_name
        if op == "const":
            regs[ins.out_reg] = _check_scalar(ins.imm, op)
            continue

        a = regs[ins.a_reg]
        if op in REDUCTION_UNARY_OPS:
            if not isinstance(a, torch_mod.Tensor):
                a = torch_mod.tensor(float(a), dtype=torch_mod.float64, device=device)
            if op == "rms_norm":
                val = float(torch_mod.sqrt(torch_mod.mean(a * a) + EPS).item())
            elif op == "mean_abs":
                val = float(torch_mod.mean(torch_mod.abs(a)).item())
            else:
                val = float(torch_mod.max(torch_mod.abs(a)).item()) if a.numel() else 0.0
            regs[ins.out_reg] = _check_scalar(val, op)
            continue

        if op == "mean_dot":
            b = regs[ins.b_reg]
            val = float(torch_mod.mean(a * b).item())
            regs[ins.out_reg] = _check_scalar(val, op)
            continue

        if op in UNARY_ELEMENTWISE_OPS:
            is_t = isinstance(a, torch_mod.Tensor)
            if not is_t:
                if op == "neg":
                    r = -float(a)
                elif op == "abs":
                    r = abs(float(a))
                elif op == "sign":
                    r = 1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0)
                elif op == "sqrt_abs":
                    r = math.sqrt(abs(float(a)))
                elif op == "rsqrt_safe":
                    r = 1.0 / math.sqrt(abs(float(a)) + EPS)
                elif op == "square":
                    uc = max(-1e6, min(1e6, float(a)))
                    r = uc * uc
                elif op == "tanh":
                    r = math.tanh(float(a))
                elif op == "softsign":
                    r = float(a) / (1.0 + abs(float(a)))
                elif op == "log1p_abs":
                    r = math.log1p(abs(float(a)))
                elif op == "clip_unit":
                    r = max(-1.0, min(1.0, float(a)))
                else:
                    r = math.exp(-min(abs(float(a)), 80.0))
                regs[ins.out_reg] = _check_scalar(r, op)
            else:
                if op == "neg":
                    t = -a
                elif op == "abs":
                    t = torch_mod.abs(a)
                elif op == "sign":
                    t = torch_mod.sign(a)
                elif op == "sqrt_abs":
                    t = torch_mod.sqrt(torch_mod.abs(a))
                elif op == "rsqrt_safe":
                    t = torch_mod.rsqrt(torch_mod.abs(a) + EPS)
                elif op == "square":
                    c = torch_mod.clamp(a, -1e6, 1e6)
                    t = c * c
                elif op == "tanh":
                    t = torch_mod.tanh(a)
                elif op == "softsign":
                    t = a / (1.0 + torch_mod.abs(a))
                elif op == "log1p_abs":
                    t = torch_mod.log1p(torch_mod.abs(a))
                elif op == "clip_unit":
                    t = torch_mod.clamp(a, -1.0, 1.0)
                else:
                    t = torch_mod.exp(-torch_mod.clamp(torch_mod.abs(a), max=80.0))
                if not bool(torch_mod.all(torch_mod.isfinite(t)).item()) or float(torch_mod.max(torch_mod.abs(t)).item()) > MAX_ABS_VALUE:
                    raise CandidateDivergenceError(f"Non-finite or overflow in torch_gpu {op}")
                regs[ins.out_reg] = t
            continue

        b = regs[ins.b_reg]
        if op == "lerp":
            w_raw = float(regs[ins.c_reg])
            if not math.isfinite(w_raw):
                raise CandidateDivergenceError("Non-finite weight in torch_gpu lerp")
            w = max(0.0, min(1.0, w_raw))
            res = (1.0 - w) * a + w * b
        elif op == "add":
            res = a + b
        elif op == "sub":
            res = a - b
        elif op == "mul":
            res = a * b
        elif op == "div_pos":
            denom = (torch_mod.abs(b) if isinstance(b, torch_mod.Tensor) else abs(float(b))) + EPS
            res = a / denom
        elif op == "max":
            if isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor):
                res = torch_mod.maximum(a, b)
            elif isinstance(a, torch_mod.Tensor):
                res = torch_mod.clamp(a, min=float(b))
            elif isinstance(b, torch_mod.Tensor):
                res = torch_mod.clamp(b, min=float(a))
            else:
                res = max(float(a), float(b))
        elif op == "min":
            if isinstance(a, torch_mod.Tensor) and isinstance(b, torch_mod.Tensor):
                res = torch_mod.minimum(a, b)
            elif isinstance(a, torch_mod.Tensor):
                res = torch_mod.clamp(a, max=float(b))
            elif isinstance(b, torch_mod.Tensor):
                res = torch_mod.clamp(b, max=float(a))
            else:
                res = min(float(a), float(b))
        else:  # clip_sym
            bound = (torch_mod.abs(b) if isinstance(b, torch_mod.Tensor) else abs(float(b))) + EPS
            if isinstance(a, torch_mod.Tensor):
                if isinstance(bound, torch_mod.Tensor):
                    res = torch_mod.maximum(torch_mod.minimum(a, bound), -bound)
                else:
                    res = torch_mod.clamp(a, -float(bound), float(bound))
            elif isinstance(bound, torch_mod.Tensor):
                at = torch_mod.full_like(bound, float(a))
                res = torch_mod.maximum(torch_mod.minimum(at, bound), -bound)
            else:
                res = max(-float(bound), min(float(bound), float(a)))

        if isinstance(res, torch_mod.Tensor):
            if not bool(torch_mod.all(torch_mod.isfinite(res)).item()) or float(torch_mod.max(torch_mod.abs(res)).item()) > MAX_ABS_VALUE:
                raise CandidateDivergenceError(f"Non-finite or overflow in torch_gpu {op}")
            regs[ins.out_reg] = res
        else:
            regs[ins.out_reg] = _check_scalar(float(res), op)


def step_torch_gpu(
    compiled: CompiledAlgIR,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    import torch  # type: ignore  # strictly lazy inside GPU path

    if hasattr(torch, "cuda") and torch.cuda.is_available():
        try:
            probe_val = float((torch.ones(1, dtype=torch.float32, device="cuda:0") + 1.0).item())
            if probe_val != 2.0:
                raise RuntimeError(f"CUDA kernel probe returned unexpected value {probe_val}")
        except Exception as exc:
            raise RuntimeError(
                f"CUDA device detected but PyTorch CUDA kernel execution is incompatible/unavailable: {exc}"
            ) from exc
        device = torch.device("cuda:0")
    elif getattr(getattr(torch, "backends", None), "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        raise RuntimeError("No GPU accelerator available for torch_gpu backend")

    g_arr = np.asarray(g, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    _check_array_fast(g_arr, "grad_input")
    _check_array_fast(x_arr, "param_input")

    gt = torch.as_tensor(g_arr, dtype=torch.float64, device=device)
    xt = torch.as_tensor(x_arr, dtype=torch.float64, device=device)
    mt = torch.as_tensor(state.m, dtype=torch.float64, device=device)
    vt = torch.as_tensor(state.v, dtype=torch.float64, device=device)
    pgt = torch.as_tensor(state.prev_g, dtype=torch.float64, device=device)
    pxt = torch.as_tensor(state.prev_x, dtype=torch.float64, device=device)

    gn = float(torch.sqrt(torch.mean(gt * gt) + EPS).item())
    xn = float(torch.sqrt(torch.mean(xt * xt) + EPS).item())

    regs: list[Any] = [None] * compiled.n_regs
    regs[REG_G] = gt
    regs[REG_X] = xt
    regs[REG_M] = mt
    regs[REG_V] = vt
    regs[REG_PREV_G] = pgt
    regs[REG_PREV_X] = pxt
    regs[REG_T] = float(state.t)
    regs[REG_LR] = float(lr)
    regs[REG_GN] = gn
    regs[REG_XN] = xn

    n_m = compiled.n_m
    n_v = compiled.n_v
    _torch_eval_slice(compiled.instrs[:n_m], regs, torch, device)
    nm_raw = regs[compiled.m_reg]
    nm_t = nm_raw.expand_as(xt).clone() if isinstance(nm_raw, torch.Tensor) else torch.full_like(xt, float(nm_raw))

    _torch_eval_slice(compiled.instrs[n_m : n_m + n_v], regs, torch, device)
    nv_raw = regs[compiled.v_reg]
    nv_t = nv_raw.expand_as(xt).clone() if isinstance(nv_raw, torch.Tensor) else torch.full_like(xt, float(nv_raw))

    regs[REG_M] = nm_t
    regs[REG_V] = nv_t
    _torch_eval_slice(compiled.instrs[n_m + n_v :], regs, torch, device)
    nd_raw = regs[compiled.d_reg]
    delta_t = nd_raw.expand_as(xt).clone() if isinstance(nd_raw, torch.Tensor) else torch.full_like(xt, float(nd_raw))
    nx_t = xt - float(lr) * delta_t
    if not bool(torch.all(torch.isfinite(nx_t)).item()) or float(torch.max(torch.abs(nx_t)).item()) > MAX_ABS_VALUE:
        raise CandidateDivergenceError("Overflow/non-finite new_x in torch_gpu")
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    return (
        nx_t.detach().cpu().numpy(),
        OptimizerState(
            m=nm_t.detach().cpu().numpy(),
            v=nv_t.detach().cpu().numpy(),
            prev_g=g_arr.copy(),
            prev_x=x_arr.copy(),
            t=state.t + 1,
        ),
        delta_t.detach().cpu().numpy(),
    )


# ---------------------------------------------------------------------------
# Unified Dispatch & Fallback Runner
# ---------------------------------------------------------------------------
SUPPORTED_BACKENDS = ("native_c", "compiled_numpy", "pure_python", "torch_gpu", "reference_ast")


def execute_step(
    program: AlgIRProgram,
    state: OptimizerState,
    g: np.ndarray,
    x: np.ndarray,
    lr: float,
    *,
    backend: str = "auto",
    compiled: Optional[CompiledAlgIR] = None,
    fallback_chain: Sequence[str] = ("native_c", "compiled_numpy", "pure_python"),
    stats_out: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, OptimizerState, np.ndarray]:
    """Execute one step on the chosen backend with deterministic fallback on runtime failure."""
    if backend == "reference_ast":
        return step_reference_ast(program, state, g, x, lr)

    comp = compiled if compiled is not None else compile_program(program)
    if backend == "auto":
        order = list(fallback_chain)
    else:
        order = [backend] + [b for b in fallback_chain if b != backend]

    last_exc: Optional[Exception] = None
    for idx, candidate in enumerate(order):
        try:
            if candidate == "native_c":
                res = step_native_c(comp, state, g, x, lr)
            elif candidate == "compiled_numpy":
                res = step_compiled_numpy(comp, state, g, x, lr)
            elif candidate == "pure_python":
                res = step_pure_python(comp, state, g, x, lr)
            elif candidate == "torch_gpu":
                res = step_torch_gpu(comp, state, g, x, lr)
            elif candidate == "reference_ast":
                res = step_reference_ast(program, state, g, x, lr)
            else:
                raise ValueError(f"Unknown execution backend: {candidate!r}")
            if stats_out is not None:
                stats_out["selected_backend"] = candidate
                stats_out["fallback_used"] = idx > 0
            return res
        except CandidateDivergenceError:
            # Candidate divergence is mathematical invalidity, never fallback away from it.
            raise
        except Exception as exc:
            last_exc = exc
            if stats_out is not None:
                stats_out.setdefault("fallback_events", []).append(f"{candidate}:{type(exc).__name__}")
            continue

    raise RuntimeError(f"All execution backends failed for {order}: {last_exc}") from last_exc
