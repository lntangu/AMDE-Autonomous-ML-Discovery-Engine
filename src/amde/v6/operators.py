"""Type-safe genetic, E-Graph, Wake-Sleep motif, and budgeted polishing operators for AlgIR."""

from __future__ import annotations

import copy
import math
import random
from typing import Any, Callable, Optional

import numpy as np

from .egraph import canonicalize_ir_node
from .ir import (
    ALL_OPS,
    BINARY_ELEMENTWISE_OPS,
    MAX_ABS_CONST,
    MAX_DEPTH,
    MAX_NODES_PER_EXPR,
    MAX_TOTAL_NODES,
    REDUCTION_BINARY_OPS,
    REDUCTION_UNARY_OPS,
    SCALAR_VARS,
    TERNARY_OPS,
    UNARY_ELEMENTWISE_OPS,
    VEC_VARS,
    AlgIRProgram,
    IRNode,
    IRType,
    IRValidationError,
    const_node,
    make_op_node,
    program_extract_constants,
    program_with_constants,
    var_node,
)
from .qd_archive import MotifLibrary


_SCALAR_CONST_POOL = (-1.0, -0.5, -0.1, 0.0, 0.01, 0.05, 0.1, 0.5, 0.9, 0.99, 0.999, 1.0, 2.0)
_UNARY_LIST = sorted(UNARY_ELEMENTWISE_OPS)
_RED_UNARY_LIST = sorted(REDUCTION_UNARY_OPS)
_BINARY_LIST = sorted(BINARY_ELEMENTWISE_OPS)


def random_expr(
    rng: random.Random,
    *,
    target_type: IRType,
    max_depth: int = 4,
    allow_vars: Optional[set[str]] = None,
) -> IRNode:
    """Generates a valid typed random IRNode bounded by max_depth."""
    if max_depth <= 1 or (max_depth <= 2 and rng.random() < 0.35):
        if target_type == IRType.SCALAR:
            if rng.random() < 0.65:
                return const_node(rng.choice(_SCALAR_CONST_POOL))
            choices = sorted(SCALAR_VARS & allow_vars) if allow_vars else sorted(SCALAR_VARS)
            return var_node(rng.choice(choices))
        choices = sorted(VEC_VARS & allow_vars) if allow_vars else sorted(VEC_VARS)
        return var_node(rng.choice(choices))

    next_d = max_depth - 1
    if target_type == IRType.SCALAR:
        roll = rng.random()
        if roll < 0.25:
            return make_op_node(rng.choice(_UNARY_LIST), [random_expr(rng, target_type=IRType.SCALAR, max_depth=next_d, allow_vars=allow_vars)])
        if roll < 0.50:
            return make_op_node(rng.choice(_RED_UNARY_LIST), [random_expr(rng, target_type=IRType.VEC, max_depth=next_d, allow_vars=allow_vars)])
        if roll < 0.65:
            return make_op_node(
                "mean_dot",
                [
                    random_expr(rng, target_type=IRType.VEC, max_depth=next_d, allow_vars=allow_vars),
                    random_expr(rng, target_type=IRType.VEC, max_depth=next_d, allow_vars=allow_vars),
                ],
            )
        if roll < 0.90:
            return make_op_node(
                rng.choice(_BINARY_LIST),
                [
                    random_expr(rng, target_type=IRType.SCALAR, max_depth=next_d, allow_vars=allow_vars),
                    random_expr(rng, target_type=IRType.SCALAR, max_depth=next_d, allow_vars=allow_vars),
                ],
            )
        return make_op_node(
            "lerp",
            [
                random_expr(rng, target_type=IRType.SCALAR, max_depth=next_d, allow_vars=allow_vars),
                random_expr(rng, target_type=IRType.SCALAR, max_depth=next_d, allow_vars=allow_vars),
                random_expr(rng, target_type=IRType.SCALAR, max_depth=min(2, next_d), allow_vars=allow_vars),
            ],
        )

    # Target VEC
    roll = rng.random()
    if roll < 0.25:
        return make_op_node(rng.choice(_UNARY_LIST), [random_expr(rng, target_type=IRType.VEC, max_depth=next_d, allow_vars=allow_vars)])
    if roll < 0.72:
        t1 = IRType.VEC if rng.random() < 0.75 else IRType.SCALAR
        t2 = IRType.VEC if t1 == IRType.SCALAR or rng.random() < 0.55 else IRType.SCALAR
        return make_op_node(
            rng.choice(_BINARY_LIST),
            [
                random_expr(rng, target_type=t1, max_depth=next_d, allow_vars=allow_vars),
                random_expr(rng, target_type=t2, max_depth=next_d, allow_vars=allow_vars),
            ],
        )
    return make_op_node(
        "lerp",
        [
            random_expr(rng, target_type=IRType.VEC, max_depth=next_d, allow_vars=allow_vars),
            random_expr(rng, target_type=IRType.VEC, max_depth=next_d, allow_vars=allow_vars),
            random_expr(rng, target_type=IRType.SCALAR, max_depth=min(2, next_d), allow_vars=allow_vars),
        ],
    )


def random_program(rng: random.Random, *, name: str = "rand") -> AlgIRProgram:
    for _ in range(20):
        try:
            m_expr = random_expr(rng, target_type=IRType.VEC, max_depth=rng.randint(2, 4))
            if rng.random() < 0.35:
                v_expr: IRNode = const_node(0.0)
            else:
                v_expr = random_expr(rng, target_type=IRType.VEC, max_depth=rng.randint(2, 4))
            d_expr = random_expr(rng, target_type=IRType.VEC, max_depth=rng.randint(2, 4))
            return AlgIRProgram(m_expr=m_expr, v_expr=v_expr, delta_expr=d_expr, name=name)
        except IRValidationError:
            continue
    return AlgIRProgram(m_expr=var_node("g"), v_expr=const_node(0.0), delta_expr=var_node("g"), name=name)


def _list_paths(node: IRNode, path: tuple[int, ...] = ()) -> list[tuple[tuple[int, ...], IRNode]]:
    out = [(path, node)]
    for i, arg in enumerate(node.args):
        out.extend(_list_paths(arg, path + (i,)))
    return out


def _replace_at_path(node: IRNode, path: tuple[int, ...], replacement: IRNode) -> IRNode:
    if not path:
        return replacement
    idx = path[0]
    new_args = list(node.args)
    new_args[idx] = _replace_at_path(new_args[idx], path[1:], replacement)
    return make_op_node(node.op, new_args)


def _pick_slot(rng: random.Random) -> str:
    return rng.choices(["delta_expr", "m_expr", "v_expr"], weights=[0.50, 0.30, 0.20], k=1)[0]


def mutate_subtree(program: AlgIRProgram, rng: random.Random) -> AlgIRProgram:
    for _ in range(12):
        slot = _pick_slot(rng)
        target_expr = getattr(program, slot)
        paths = _list_paths(target_expr)
        path, sub = rng.choice(paths)
        avail_d = max(1, min(3, MAX_DEPTH - len(path)))
        new_sub = random_expr(rng, target_type=sub.ir_type, max_depth=avail_d)
        try:
            updated_expr = _replace_at_path(target_expr, path, new_sub)
            kwargs = {"m_expr": program.m_expr, "v_expr": program.v_expr, "delta_expr": program.delta_expr}
            kwargs[slot] = updated_expr
            return AlgIRProgram(**kwargs, name=program.name)  # type: ignore[arg-type]
        except IRValidationError:
            continue
    return program


def mutate_point(program: AlgIRProgram, rng: random.Random) -> AlgIRProgram:
    for _ in range(12):
        slot = _pick_slot(rng)
        target_expr = getattr(program, slot)
        paths = _list_paths(target_expr)
        path, sub = rng.choice(paths)
        if sub.op == "const":
            cur = float(sub.value if sub.value is not None else 0.0)
            if abs(cur) < 1e-6:
                new_val = rng.choice((-0.1, 0.05, 0.1, 0.5, 0.9, 1.0))
            else:
                new_val = cur * math.exp(rng.gauss(0.0, 0.4))
            replacement = const_node(new_val)
        elif sub.op == "var":
            if sub.ir_type == IRType.VEC:
                replacement = var_node(rng.choice(sorted(VEC_VARS)))
            else:
                replacement = var_node(rng.choice(sorted(SCALAR_VARS)))
        elif sub.op in UNARY_ELEMENTWISE_OPS:
            replacement = make_op_node(rng.choice(_UNARY_LIST), sub.args)
        elif sub.op in REDUCTION_UNARY_OPS:
            replacement = make_op_node(rng.choice(_RED_UNARY_LIST), sub.args)
        elif sub.op in BINARY_ELEMENTWISE_OPS:
            replacement = make_op_node(rng.choice(_BINARY_LIST), sub.args)
        else:
            continue

        try:
            updated = _replace_at_path(target_expr, path, replacement)
            kwargs = {"m_expr": program.m_expr, "v_expr": program.v_expr, "delta_expr": program.delta_expr}
            kwargs[slot] = updated
            return AlgIRProgram(**kwargs, name=program.name)  # type: ignore[arg-type]
        except IRValidationError:
            continue
    return program


def crossover(p1: AlgIRProgram, p2: AlgIRProgram, rng: random.Random) -> AlgIRProgram:
    for _ in range(12):
        slot = _pick_slot(rng)
        expr1 = getattr(p1, slot)
        expr2 = getattr(p2, slot)
        p1_paths = _list_paths(expr1)
        p2_paths = _list_paths(expr2)
        path1, sub1 = rng.choice(p1_paths)
        matching = [sub for _, sub in p2_paths if sub.ir_type == sub1.ir_type]
        if not matching:
            continue
        donor = rng.choice(matching)
        try:
            updated = _replace_at_path(expr1, path1, donor)
            kwargs = {"m_expr": p1.m_expr, "v_expr": p1.v_expr, "delta_expr": p1.delta_expr}
            kwargs[slot] = updated
            return AlgIRProgram(**kwargs, name=p1.name)  # type: ignore[arg-type]
        except IRValidationError:
            continue
    return p1


def egraph_rewrite_mutate(program: AlgIRProgram, rng: random.Random) -> AlgIRProgram:
    """Applies algebraic simplification before structurally exploring a fresh variation."""
    slot = _pick_slot(rng)
    expr = getattr(program, slot)
    try:
        simplified = canonicalize_ir_node(expr, max_iters=3, max_eclasses=256)
    except Exception:
        simplified = expr

    # Wrap or mutate simplified sub-expression to bridge from canonical basin
    try:
        if rng.random() < 0.5 and simplified.ir_type == IRType.VEC:
            op_name = rng.choice(("lerp", "add", "mul", "clip_sym", "div_pos"))
            if op_name == "lerp":
                cand_expr = make_op_node(
                    "lerp",
                    [simplified, random_expr(rng, target_type=IRType.VEC, max_depth=2), const_node(rng.choice((0.1, 0.5, 0.9)))],
                )
            elif op_name == "div_pos":
                cand_expr = make_op_node("div_pos", [simplified, make_op_node("rms_norm", [var_node("g")])])
            else:
                cand_expr = make_op_node(
                    op_name,
                    [simplified, random_expr(rng, target_type=IRType.VEC, max_depth=2)],
                )
        else:
            kwargs = {"m_expr": program.m_expr, "v_expr": program.v_expr, "delta_expr": program.delta_expr}
            kwargs[slot] = simplified
            return mutate_subtree(AlgIRProgram(**kwargs, name=program.name), rng)  # type: ignore[arg-type]

        kwargs = {"m_expr": program.m_expr, "v_expr": program.v_expr, "delta_expr": program.delta_expr}
        kwargs[slot] = cand_expr
        return AlgIRProgram(**kwargs, name=program.name)  # type: ignore[arg-type]
    except IRValidationError:
        return mutate_point(program, rng)


def motif_inject(
    program: AlgIRProgram,
    motif_library: MotifLibrary,
    rng: random.Random,
) -> AlgIRProgram:
    """Injects a Wake-Sleep learned motif from MotifLibrary into a type-compatible position."""
    if not motif_library.motifs:
        return mutate_subtree(program, rng)
    for _ in range(10):
        slot = _pick_slot(rng)
        expr = getattr(program, slot)
        paths = _list_paths(expr)
        path, sub = rng.choice(paths)
        motif = motif_library.sample_motif(rng, required_type=sub.ir_type)
        if motif is None:
            continue
        try:
            updated = _replace_at_path(expr, path, motif.node)
            kwargs = {"m_expr": program.m_expr, "v_expr": program.v_expr, "delta_expr": program.delta_expr}
            kwargs[slot] = updated
            return AlgIRProgram(**kwargs, name=program.name)  # type: ignore[arg-type]
        except IRValidationError:
            continue
    return mutate_subtree(program, rng)


def polish_constants(
    program: AlgIRProgram,
    eval_fn: Callable[[AlgIRProgram], dict[str, Any]],
    rng: random.Random,
    *,
    current_eval: dict[str, Any],
    max_evals: int = 4,
) -> tuple[AlgIRProgram, dict[str, Any], int]:
    """Memetic pattern search over scalar constants, counting every evaluation strictly."""
    consts = program_extract_constants(program)
    if not consts or max_evals <= 0:
        return program, current_eval, 0

    best_prog = program
    best_eval = current_eval
    best_consts = list(consts)
    evals_used = 0
    indices = list(range(len(best_consts)))
    rng.shuffle(indices)

    for idx in indices:
        if evals_used >= max_evals:
            break
        base_val = best_consts[idx]
        step = max(0.05, abs(base_val) * 0.35)
        for sign in (-1.0, 1.0):
            if evals_used >= max_evals:
                break
            trial_consts = list(best_consts)
            cand_val = max(-MAX_ABS_CONST, min(MAX_ABS_CONST, base_val + sign * step))
            if abs(cand_val - base_val) < 1e-9:
                continue
            trial_consts[idx] = cand_val
            try:
                cand_prog = program_with_constants(best_prog, trial_consts)
            except IRValidationError:
                continue
            res = eval_fn(cand_prog)
            evals_used += 1
            if float(res["fitness"]) > float(best_eval["fitness"]) + 1e-12:
                best_prog = cand_prog
                best_eval = res
                best_consts = trial_consts
                break
    return best_prog, best_eval, evals_used
