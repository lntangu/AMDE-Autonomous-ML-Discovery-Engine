"""Layer 1: AST normalization, E-Graph canonicalization, and structural similarity."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Tuple

from amde.v6.egraph import canonicalize_program
from amde.v6.ir import AlgIRProgram, IRNode


def _iter_node_tokens(node: IRNode, role: str) -> list[str]:
    tokens: list[str] = []
    stack: list[tuple[IRNode, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if cur.op == "var":
            tokens.append(f"{role}:var:{cur.name}")
        elif cur.op == "const":
            val = round(float(cur.value or 0.0), 3)
            tokens.append(f"{role}:const:{val}")
        else:
            tokens.append(f"{role}:op:{cur.op}:d{min(depth, 6)}")
        for child in cur.args:
            stack.append((child, depth + 1))
    return tokens


def extract_ast_tokens(program: AlgIRProgram, *, strip_constants: bool = False) -> tuple[str, ...]:
    """Extracts multiset tokens representing AST operator structure and optional constants."""
    raw = (
        _iter_node_tokens(program.m_expr, "m")
        + _iter_node_tokens(program.v_expr, "v")
        + _iter_node_tokens(program.delta_expr, "d")
    )
    if strip_constants:
        return tuple(tok if ":const:" not in tok else tok.split(":const:")[0] + ":const:*" for tok in raw)
    return tuple(raw)


def _node_count(node: IRNode) -> int:
    return 1 + sum(_node_count(c) for c in node.args)


def compute_ast_multiset_similarity(tokens_a: Iterable[str], tokens_b: Iterable[str]) -> float:
    """Weighted Jaccard similarity over canonicalized AST token multisets."""
    ca = Counter(tokens_a)
    cb = Counter(tokens_b)
    if not ca and not cb:
        return 1.0
    all_keys = set(ca) | set(cb)
    inter = sum(min(ca[k], cb[k]) for k in all_keys)
    union = sum(max(ca[k], cb[k]) for k in all_keys)
    return float(inter / union) if union > 0 else 0.0


@dataclass(frozen=True)
class CanonicalStructureReport:
    raw_structural_hash: str
    canonical_structural_hash: str
    canonical_program: AlgIRProgram
    canonical_pretty: str
    tokens_exact: Tuple[str, ...]
    tokens_skeleton: Tuple[str, ...]
    node_count: int
    ops_used: Tuple[str, ...]


def analyze_canonical_structure(program: AlgIRProgram) -> CanonicalStructureReport:
    """Canonicalizes an AlgIRProgram with AMDE's E-Graph and extracts structural features."""
    canon_prog, canon_hash = canonicalize_program(program)
    toks_exact = extract_ast_tokens(canon_prog, strip_constants=False)
    toks_skel = extract_ast_tokens(canon_prog, strip_constants=True)
    ops = sorted(
        {
            tok.split(":")[2]
            for tok in toks_exact
            if tok.split(":")[1] == "op"
        }
    )
    total_nodes = (
        _node_count(canon_prog.m_expr)
        + _node_count(canon_prog.v_expr)
        + _node_count(canon_prog.delta_expr)
    )
    return CanonicalStructureReport(
        raw_structural_hash=program.structural_hash(),
        canonical_structural_hash=canon_hash,
        canonical_program=canon_prog,
        canonical_pretty=canon_prog.describe(),
        tokens_exact=toks_exact,
        tokens_skeleton=toks_skel,
        node_count=total_nodes,
        ops_used=tuple(ops),
    )
