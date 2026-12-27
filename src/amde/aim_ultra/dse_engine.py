"""Compositional Discovery Space Evolution (DSE-001 + SUB-004) for AIM ULTRA.

Integrates typed dependency-aware compositional synthesis semantics from
`amde.v7.compositional` (`SemanticRole`, `verify_state_dependency`,
`classify_subtree_role`, `TypedMotif`) with strict Type 1–5 `validate_dse_change`
expressivity gating, E-Graph canonicalization (`use_egraph=True`), automated
Type 1/Type 2 macro-library abstraction from verified winners, and diverse
combinator synthesis deduplicated by `program_sha256` and `canonical_program_hash`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import random
from typing import Any, Mapping, Sequence

_logger = logging.getLogger(__name__)

from amde.v6.ir import AlgIRProgram as V6AlgIRProgram
from amde.v7.compositional import (
    SemanticRole,
    classify_subtree_role as v7_classify_subtree_role,
    verify_state_dependency as v7_verify_state_dependency,
)

from .contracts import (
    AuthorityRole,
    ContractValidationError,
    DseChangeType,
    DseClassificationError,
    EvidencePointer,
    InvalidCandidateError,
    TamperDetectedError,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    sha256_canonical,
    sha256_text,
)
from .interfaces import (
    CapabilityGapCertificate,
    DseChangeProposal,
    validate_dse_change,
)
from .ir import (
    MAX_DEPTH,
    MAX_NODES_PER_EXPR,
    MAX_TOTAL_NODES,
    AlgIRNode,
    AlgIRProgram,
    canonicalize_node,
    canonicalize_program,
    check_native_program_compatibility,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
    op_node,
    operator_registry_digest,
    validate_program,
    var_node,
)


# ---------------------------------------------------------------------------
# Typed AST introspection & dependency flow verification (v7 + v2 compatible)
# ---------------------------------------------------------------------------


def _collect_vars(node: AlgIRNode) -> set[str]:
    out: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.op == "var" and cur.name is not None:
            out.add(cur.name)
        stack.extend(cur.args)
    return out


def _collect_ops(node: AlgIRNode) -> set[str]:
    out: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        out.add(cur.op)
        stack.extend(cur.args)
    return out


def _iter_subtrees(node: AlgIRNode, *, min_nodes: int = 2, max_nodes: int = 14) -> list[AlgIRNode]:
    subtrees: list[AlgIRNode] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        cnt = cur.node_count()
        if min_nodes <= cnt <= max_nodes and cur.depth() <= 5:
            subtrees.append(cur)
        stack.extend(cur.args)
    return subtrees


def verify_state_dependency(program: AlgIRProgram) -> dict[str, Any]:
    """Audit live register dataflow across `(m_expr -> v_expr -> delta_expr)`.

    Delegates directly to `amde.v7.compositional.verify_state_dependency` when the
    program is v6-compatible, and preserves identical live-flow semantics for AIM ULTRA v2
    extensions (such as vector-weight `lerp`).
    """
    compat, _ = check_native_program_compatibility(program)
    if compat:
        try:
            v6_prog = V6AlgIRProgram.from_dict(program.to_v6_dict())
            return v7_verify_state_dependency(v6_prog)
        except Exception as exc:
            _logger.debug("v6 verify_state_dependency delegation failed; using v2 live-flow check: %s", exc)

    m_vars = _collect_vars(program.m_expr)
    v_vars = _collect_vars(program.v_expr)
    d_vars = _collect_vars(program.delta_expr)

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


def classify_subtree_role(node: AlgIRNode) -> SemanticRole | None:
    """Classify an AlgIR v2 subtree into a compositional `SemanticRole`."""
    if node.node_count() < 2 or node.node_count() > 14 or node.depth() > 5:
        return None
    # Delegate to v7 classifier when node has no v2-only vector-weight lerp.
    try:
        from amde.v6.ir import IRNode as V6IRNode

        v6_node = V6IRNode.from_dict(node.to_dict())
        return v7_classify_subtree_role(v6_node)
    except Exception as exc:
        _logger.debug("v7 classify_subtree_role delegation failed; using v2 classifier: %s", exc)

    ops = _collect_ops(node)
    vrs = _collect_vars(node)
    if node.ir_type.value == "scalar":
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


# ---------------------------------------------------------------------------
# Typed Motif Library & Candidate Bundle Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TypedMotif:
    role: SemanticRole
    node: AlgIRNode
    structural_key: str
    canonical_hash: str
    score: float
    occurrence_count: int = 1
    source_hashes: tuple[str, ...] = ()
    macro_id: str | None = None


@dataclass(frozen=True)
class DseCandidateBundle:
    proposal: DseChangeProposal
    program: AlgIRProgram
    rules_applied: tuple[str, ...]
    validation_result: dict[str, Any]
    is_promotion_candidate: bool = False
    program_sha256: str = ""
    canonical_program_hash: str = ""
    source_kind: str = "typed_dse"
    dependency_flow: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.program_sha256:
            object.__setattr__(self, "program_sha256", self.program.structural_hash())
        if not self.canonical_program_hash:
            object.__setattr__(self, "canonical_program_hash", self.program.structural_hash())


class CompositionalMotifLibrary:
    """Role-indexed library of canonicalized reusable AlgIR v2 subtrees & macros."""

    def __init__(self, max_per_role: int = 16) -> None:
        self.max_per_role = require_int_not_bool(max_per_role, "max_per_role", min_value=1, max_value=128)
        self.by_role: dict[SemanticRole, dict[str, TypedMotif]] = {r: {} for r in SemanticRole}
        self.macros: dict[str, TypedMotif] = {}

    def register_macro(self, motif: TypedMotif) -> str:
        macro_id = motif.macro_id or f"macro_{motif.role.value}_{motif.canonical_hash[:10]}"
        enriched = TypedMotif(
            role=motif.role,
            node=motif.node,
            structural_key=motif.structural_key,
            canonical_hash=motif.canonical_hash,
            score=motif.score,
            occurrence_count=motif.occurrence_count,
            source_hashes=motif.source_hashes,
            macro_id=macro_id,
        )
        self.macros[macro_id] = enriched
        bucket = self.by_role[motif.role]
        prev = bucket.get(motif.canonical_hash)
        if prev is None or enriched.score >= prev.score:
            bucket[motif.canonical_hash] = enriched
        self._prune_role(motif.role)
        return macro_id

    def _prune_role(self, role: SemanticRole) -> None:
        bucket = self.by_role[role]
        if len(bucket) > self.max_per_role:
            keep = sorted(bucket.values(), key=lambda m: (m.occurrence_count, m.score), reverse=True)[: self.max_per_role]
            self.by_role[role] = {m.canonical_hash: m for m in keep}

    def ingest_programs(
        self,
        programs: Sequence[AlgIRProgram | tuple[AlgIRProgram, float]],
        *,
        min_nodes: int = 2,
        max_nodes: int = 14,
    ) -> list[TypedMotif]:
        added: list[TypedMotif] = []
        for item in programs:
            if isinstance(item, tuple):
                if len(item) != 2:
                    raise ContractValidationError("ingest_programs tuple entries must be (program, score)")
                prog = item[0]
                score = require_finite_float(item[1], "ingest_programs.score")
            else:
                prog, score = item, 1.0
            validate_program(prog)
            prog_hash = prog.structural_hash()
            for expr in (prog.m_expr, prog.v_expr, prog.delta_expr):
                for sub in _iter_subtrees(expr, min_nodes=min_nodes, max_nodes=max_nodes):
                    canon_sub = canonicalize_node(sub)
                    role = classify_subtree_role(canon_sub)
                    if role is None:
                        continue
                    chash = sha256_text(canon_sub.canonical_json())
                    bucket = self.by_role[role]
                    prev = bucket.get(chash)
                    if prev is None:
                        motif = TypedMotif(
                            role=role,
                            node=canon_sub,
                            structural_key=canon_sub.to_pretty(),
                            canonical_hash=chash,
                            score=score,
                            occurrence_count=1,
                            source_hashes=(prog_hash,),
                        )
                    else:
                        srcs = tuple(sorted(set(prev.source_hashes) | {prog_hash}))
                        motif = TypedMotif(
                            role=role,
                            node=canon_sub,
                            structural_key=canon_sub.to_pretty(),
                            canonical_hash=chash,
                            score=max(prev.score, score),
                            occurrence_count=len(srcs),
                            source_hashes=srcs,
                            macro_id=prev.macro_id,
                        )
                    bucket[chash] = motif
                    added.append(motif)
        for role in SemanticRole:
            self._prune_role(role)
        return added

    def motifs_for_role(self, role: SemanticRole) -> list[TypedMotif]:
        return sorted(self.by_role[role].values(), key=lambda m: (m.occurrence_count, m.score), reverse=True)

    def total_motifs(self) -> int:
        return sum(len(b) for b in self.by_role.values())


# ---------------------------------------------------------------------------
# CompositionalDseEngine (DSE-001 + SUB-004)
# ---------------------------------------------------------------------------


def _build_combinator_programs() -> list[tuple[str, DseChangeType, str, AlgIRProgram, bool]]:
    """Construct diverse combinator/operator AlgIR v2 optimizers beyond the fixed 7-item list."""
    g = var_node("g")
    x = var_node("x")
    m = var_node("m")
    v = var_node("v")
    prev_g = var_node("prev_g")
    t = var_node("t")
    gn = var_node("gn")

    # 1. State-dependent momentum-damped lerp (reduces momentum when gradient flips sign / oscillates).
    damp_w = op_node("exp_neg", op_node("mul", const_node(0.5), op_node("abs", op_node("sub", g, prev_g))))
    state_damped_lerp = AlgIRProgram(
        name="state_damped_lerp_rms",
        m_expr=op_node("lerp", g, m, damp_w),
        v_expr=op_node("lerp", op_node("square", g), v, const_node(0.99)),
        delta_expr=op_node("mul", m, op_node("rsqrt_safe", v)),
    )

    # 2. Softsign-shaped momentum + adaptive rsqrt_safe (resists non-smooth cusps and outliers).
    softsign_rms = AlgIRProgram(
        name="softsign_rms_adaptive",
        m_expr=op_node("lerp", op_node("softsign", g), m, const_node(0.85)),
        v_expr=op_node("lerp", op_node("square", g), v, const_node(0.99)),
        delta_expr=op_node("mul", m, op_node("rsqrt_safe", v)),
    )

    # 3. AdaBelief-style gradient-innovation variance preconditioner.
    adabelief_rsqrt = AlgIRProgram(
        name="adabelief_rsqrt",
        m_expr=op_node("lerp", g, m, const_node(0.9)),
        v_expr=op_node("lerp", op_node("square", op_node("sub", g, m)), v, const_node(0.99)),
        delta_expr=op_node("mul", m, op_node("rsqrt_safe", v)),
    )

    # 4. Trust-region clip_sym over adaptive rsqrt_safe step.
    trust_clip_rms = AlgIRProgram(
        name="trust_region_clip_sym_rms",
        m_expr=op_node("lerp", g, m, const_node(0.9)),
        v_expr=op_node("lerp", op_node("square", g), v, const_node(0.99)),
        delta_expr=op_node(
            "clip_sym",
            op_node("mul", m, op_node("rsqrt_safe", v)),
            op_node("add", op_node("abs", x), const_node(1.0)),
        ),
    )

    # 5. Nesterov-style lookahead momentum.
    nesterov_mom = AlgIRProgram(
        name="nesterov_lookahead_0.90",
        m_expr=op_node("lerp", g, m, const_node(0.9)),
        v_expr=v,
        delta_expr=op_node("lerp", g, m, const_node(0.9)),
    )

    # 6. L1-EMA normalized gradient (smooth scale-invariant step).
    l1_ema_norm = AlgIRProgram(
        name="l1_ema_normalized_grad",
        m_expr=op_node("lerp", g, m, const_node(0.85)),
        v_expr=op_node("lerp", op_node("abs", g), v, const_node(0.98)),
        delta_expr=op_node("div_pos", m, op_node("add", v, const_node(0.05))),
    )

    # 7. Time-decaying 1/sqrt(1 + 0.05*t) adaptive step for stochastic gradient noise.
    time_decay_rms = AlgIRProgram(
        name="time_decay_adaptive_rms",
        m_expr=op_node("lerp", g, m, const_node(0.9)),
        v_expr=op_node("lerp", op_node("square", g), v, const_node(0.99)),
        delta_expr=op_node(
            "mul",
            op_node("mul", m, op_node("rsqrt_safe", v)),
            op_node("rsqrt_safe", op_node("add", const_node(1.0), op_node("mul", const_node(0.05), t))),
        ),
    )

    # 8. Norm-modulated softsign adaptive step.
    norm_mod_softsign = AlgIRProgram(
        name="norm_modulated_softsign_rms",
        m_expr=op_node("lerp", g, m, const_node(0.88)),
        v_expr=op_node("lerp", op_node("square", g), v, const_node(0.995)),
        delta_expr=op_node(
            "mul",
            op_node("softsign", op_node("mul", m, op_node("rsqrt_safe", v))),
            op_node("add", const_node(0.5), op_node("exp_neg", gn)),
        ),
    )

    # 9. Ratio-gated vector lerp momentum with symmetric clipping.
    ratio_w = op_node("clip_unit", op_node("div_pos", op_node("abs", m), op_node("add", op_node("abs", g), const_node(0.1))))
    ratio_gated = AlgIRProgram(
        name="ratio_gated_lerp_clip_sym",
        m_expr=op_node("lerp", g, m, ratio_w),
        v_expr=op_node("lerp", op_node("square", g), v, const_node(0.98)),
        delta_expr=op_node("clip_sym", op_node("mul", m, op_node("rsqrt_safe", v)), const_node(2.5)),
    )

    # 10. Gradient-difference stabilized softsign Lion-hybrid.
    lion_softsign = AlgIRProgram(
        name="lion_softsign_diff_scaled",
        m_expr=op_node("lerp", g, m, const_node(0.9)),
        v_expr=op_node("lerp", op_node("abs", op_node("sub", g, prev_g)), v, const_node(0.95)),
        delta_expr=op_node("div_pos", op_node("softsign", op_node("lerp", g, m, const_node(0.5))), op_node("add", v, const_node(0.1))),
    )

    return [
        (
            "state_damped_lerp_rms",
            DseChangeType.TYPE_1_MACRO,
            "State-dependent momentum-damped vector lerp with rsqrt_safe preconditioner",
            state_damped_lerp,
            True,
        ),
        (
            "softsign_rms_adaptive",
            DseChangeType.TYPE_1_MACRO,
            "Softsign gradient-shaped momentum with adaptive rsqrt_safe scaling",
            softsign_rms,
            False,
        ),
        (
            "adabelief_rsqrt",
            DseChangeType.TYPE_1_MACRO,
            "AdaBelief-style gradient innovation variance rsqrt_safe preconditioner",
            adabelief_rsqrt,
            True,
        ),
        (
            "trust_region_clip_sym_rms",
            DseChangeType.TYPE_1_MACRO,
            "State-norm trust-region clip_sym over adaptive rsqrt_safe direction",
            trust_clip_rms,
            False,
        ),
        (
            "nesterov_lookahead",
            DseChangeType.TYPE_1_MACRO,
            "Nesterov lookahead lerp composition over momentum register",
            nesterov_mom,
            False,
        ),
        (
            "l1_ema_normalized",
            DseChangeType.TYPE_1_MACRO,
            "L1-EMA normalized momentum direction",
            l1_ema_norm,
            False,
        ),
        (
            "time_decay_adaptive_rms",
            DseChangeType.TYPE_1_MACRO,
            "Step-count 1/sqrt(1+0.05*t) damped adaptive RMS rule for noisy gradients",
            time_decay_rms,
            False,
        ),
        (
            "norm_modulated_softsign_rms",
            DseChangeType.TYPE_1_MACRO,
            "Gradient-norm modulated softsign adaptive update",
            norm_mod_softsign,
            False,
        ),
        (
            "ratio_gated_lerp_clip_sym",
            DseChangeType.TYPE_1_MACRO,
            "Momentum/gradient ratio-gated vector lerp with clip_sym trust bound",
            ratio_gated,
            False,
        ),
        (
            "lion_softsign_diff_scaled",
            DseChangeType.TYPE_1_MACRO,
            "Softsign Lion-hybrid damped by gradient-difference EMA",
            lion_softsign,
            False,
        ),
    ]


class CompositionalDseEngine:
    """Compositional DSE engine implementing SUB-004 and DSE-001 with strict Type 1–5 gating."""

    def __init__(self, *, max_motifs_per_role: int = 16, ledger: Any = None) -> None:
        self._space_digest = operator_registry_digest()
        self.motif_library = CompositionalMotifLibrary(max_per_role=max_motifs_per_role)
        self.ledger = ledger
        self._space_history: list[dict[str, Any]] = []
        self._expansion_proposals: list[DseChangeProposal] = []

    @property
    def current_space_sha256(self) -> str:
        return self._space_digest

    @property
    def space_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._space_history)

    @property
    def registered_macros(self) -> dict[str, TypedMotif]:
        return dict(self.motif_library.macros)

    def _wrap_and_validate(
        self,
        *,
        proposal_id: str,
        raw_program: AlgIRProgram,
        change_type: DseChangeType,
        description: str,
        claims_new_expressive_power: bool = False,
        vcfe_certificate_id: str | None = None,
        independent_verification_ref: EvidencePointer | None = None,
        is_promotion_candidate: bool = False,
        source_kind: str = "typed_dse",
        use_egraph: bool = True,
    ) -> DseCandidateBundle:
        validate_program(raw_program)
        raw_sha = raw_program.structural_hash()
        canon = canonicalize_program(raw_program, use_egraph=use_egraph)
        cand = canon.canonical_program
        validate_program(cand)
        canon_sha = cand.structural_hash()
        dep_flow = verify_state_dependency(cand)

        new_space_sha = sha256_canonical(
            {
                "base_space": self._space_digest,
                "candidate_hash": canon_sha,
                "change_type": change_type.value,
            }
        )
        proposal = DseChangeProposal(
            proposal_id=proposal_id,
            change_type=change_type,
            description=description,
            claims_new_expressive_power=claims_new_expressive_power,
            old_space_sha256=self._space_digest,
            new_space_sha256=new_space_sha,
            vcfe_certificate_id=vcfe_certificate_id,
            independent_verification_ref=independent_verification_ref,
        )
        val_res = validate_dse_change(proposal)
        return DseCandidateBundle(
            proposal=proposal,
            program=cand,
            rules_applied=canon.rules_applied,
            validation_result=val_res,
            is_promotion_candidate=is_promotion_candidate,
            program_sha256=raw_sha,
            canonical_program_hash=canon_sha,
            source_kind=source_kind,
            dependency_flow=dep_flow,
        )

    def _base_portfolio_specs(self) -> list[tuple[str, DseChangeType, str, AlgIRProgram, bool]]:
        redundant_mom = AlgIRProgram(
            name="momentum_0.80_compressed",
            m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.8)),
            v_expr=var_node("v"),
            delta_expr=op_node("neg", op_node("neg", var_node("m"))),
        )
        clipped_mom = AlgIRProgram(
            name="clipped_momentum_0.85",
            m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.85)),
            v_expr=var_node("v"),
            delta_expr=op_node("clip_unit", var_node("m")),
        )
        rms_mom = AlgIRProgram(
            name="rms_scaled_momentum_0.85",
            m_expr=op_node("lerp", var_node("g"), var_node("m"), const_node(0.85)),
            v_expr=op_node("lerp", op_node("square", var_node("g")), var_node("v"), const_node(0.95)),
            delta_expr=op_node("mul", var_node("m"), op_node("rsqrt_safe", var_node("v"))),
        )
        return [
            ("sgd", DseChangeType.TYPE_1_MACRO, "Baseline typed SGD macro", make_sgd_program(), False),
            (
                "momentum_0.80",
                DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION,
                "Canonicalize double-neg momentum expression",
                redundant_mom,
                False,
            ),
            (
                "momentum_0.90",
                DseChangeType.TYPE_1_MACRO,
                "Classical heavy-ball momentum macro (beta=0.90)",
                make_momentum_program(beta=0.9),
                False,
            ),
            (
                "adam_like",
                DseChangeType.TYPE_1_MACRO,
                "Adaptive second-moment Adam-like macro",
                make_adam_like_program(beta1=0.9, beta2=0.999),
                True,
            ),
            (
                "sign_momentum",
                DseChangeType.TYPE_1_MACRO,
                "Sign-momentum macro (Lion-style direction)",
                make_sign_momentum_program(beta=0.9),
                False,
            ),
            (
                "clipped_momentum",
                DseChangeType.TYPE_1_MACRO,
                "Unit-clipped momentum macro",
                clipped_mom,
                False,
            ),
            (
                "rms_scaled_momentum",
                DseChangeType.TYPE_1_MACRO,
                "RMS-scaled momentum macro using rsqrt_safe",
                rms_mom,
                False,
            ),
        ]

    @staticmethod
    def _within_ast_bounds(m_expr: AlgIRNode, v_expr: AlgIRNode, delta_expr: AlgIRNode) -> bool:
        return (
            m_expr.node_count() <= MAX_NODES_PER_EXPR
            and v_expr.node_count() <= MAX_NODES_PER_EXPR
            and delta_expr.node_count() <= MAX_NODES_PER_EXPR
            and m_expr.depth() <= MAX_DEPTH
            and v_expr.depth() <= MAX_DEPTH
            and delta_expr.depth() <= MAX_DEPTH
            and (m_expr.node_count() + v_expr.node_count() + delta_expr.node_count()) <= MAX_TOTAL_NODES
        )

    def synthesize_compositional_candidates(
        self,
        parents: Sequence[AlgIRProgram],
        *,
        round_id: str = "r1",
        seed: int = 0,
        n_candidates: int = 8,
        use_egraph: bool = True,
        seen_raw_hashes: set[str] | None = None,
        seen_canon_hashes: set[str] | None = None,
    ) -> list[DseCandidateBundle]:
        """Synthesize dependency-verified AlgIR v2 programs from motif library & parents."""
        n_req = require_int_not_bool(n_candidates, "n_candidates", min_value=0, max_value=64)
        if n_req == 0 or not parents:
            return []

        rng = random.Random(int(seed))
        # Ensure motif library is seeded with parent subtrees if empty.
        if self.motif_library.total_motifs() == 0:
            self.motif_library.ingest_programs(parents)

        preconds = self.motif_library.motifs_for_role(SemanticRole.PRECONDITIONER)
        g_trans = self.motif_library.motifs_for_role(SemanticRole.GRADIENT_TRANSFORM)
        scalers = self.motif_library.motifs_for_role(SemanticRole.STEP_SCALER)
        decays = self.motif_library.motifs_for_role(SemanticRole.STATE_DECAY)

        raw_seen = seen_raw_hashes if seen_raw_hashes is not None else set()
        canon_seen = seen_canon_hashes if seen_canon_hashes is not None else set()
        out: list[DseCandidateBundle] = []

        max_attempts = max(n_req * 4, 16)
        for attempt in range(max_attempts):
            if len(out) >= n_req:
                break
            p1 = rng.choice(parents)
            p2 = rng.choice(parents)
            m_expr = p1.m_expr
            v_expr = p2.v_expr
            d_expr = p1.delta_expr

            mode = attempt % 4
            if mode == 0 and preconds:
                if decays and rng.random() < 0.7:
                    d_cand = rng.choice(decays).node
                    if "m" in _collect_vars(d_cand):
                        m_expr = d_cand
                base_d = rng.choice(preconds).node
                if scalers and rng.random() < 0.65:
                    sc = rng.choice(scalers).node
                    try:
                        d_expr = op_node("mul", base_d, sc)
                    except InvalidCandidateError:
                        d_expr = base_d
                else:
                    d_expr = base_d
            elif mode == 1 and g_trans:
                gt = rng.choice(g_trans).node
                try:
                    d_expr = op_node("div_pos", gt, op_node("sqrt_abs", var_node("v")))
                    if not (_collect_vars(v_expr) & {"g", "m"}):
                        v_expr = op_node(
                            "lerp",
                            op_node("square", var_node("g")),
                            var_node("v"),
                            const_node(0.99),
                        )
                except InvalidCandidateError:
                    continue
            elif mode == 2 and g_trans and preconds:
                gt = rng.choice(g_trans).node
                pr = rng.choice(preconds).node
                try:
                    d_expr = op_node("clip_sym", op_node("mul", gt, op_node("rsqrt_safe", op_node("add", op_node("abs", pr), const_node(0.1)))), const_node(2.0))
                except InvalidCandidateError:
                    continue
            else:
                if "m" not in _collect_vars(d_expr) and "v" in _collect_vars(d_expr):
                    d_expr = op_node("div_pos", var_node("m"), op_node("sqrt_abs", var_node("v")))
                elif scalers:
                    sc = rng.choice(scalers).node
                    try:
                        d_expr = op_node("mul", d_expr, sc)
                    except InvalidCandidateError:
                        continue

            if not self._within_ast_bounds(m_expr, v_expr, d_expr):
                continue

            try:
                raw_prog = AlgIRProgram(
                    name=f"comp_synth_{round_id}_{attempt}",
                    m_expr=m_expr,
                    v_expr=v_expr,
                    delta_expr=d_expr,
                    metadata={"source": "compositional_dse_synthesis", "mode": mode},
                )
            except InvalidCandidateError:
                continue

            dep = verify_state_dependency(raw_prog)
            if not dep["valid_dependency_flow"]:
                continue

            raw_sha = raw_prog.structural_hash()
            if raw_sha in raw_seen:
                continue

            try:
                bundle = self._wrap_and_validate(
                    proposal_id=f"{round_id}:comp_{len(out)}_{raw_sha[:8]}",
                    raw_program=raw_prog,
                    change_type=DseChangeType.TYPE_1_MACRO,
                    description=f"Compositional motif synthesis (mode={mode}) from verified library",
                    source_kind="compositional_motif_synthesis",
                    use_egraph=use_egraph,
                )
            except Exception as exc:
                _logger.debug("Skipping invalid compositional motif synthesis candidate (%s, mode=%s): %s", raw_sha[:8], mode, exc)
                continue

            if not bundle.dependency_flow.get("valid_dependency_flow", False):
                continue
            if bundle.canonical_program_hash in canon_seen:
                continue

            raw_seen.add(bundle.program_sha256)
            canon_seen.add(bundle.canonical_program_hash)
            out.append(bundle)

        return out

    def abstract_motifs_from_winners(
        self,
        winners: Sequence[AlgIRProgram | tuple[AlgIRProgram, float] | DseCandidateBundle],
        *,
        min_occurrences: int = 2,
        min_nodes: int = 2,
        max_nodes: int = 14,
        max_new_macros: int = 8,
        round_id: str = "r1",
        seed: int = 0,
    ) -> dict[str, Any]:
        """Automated Type 1 / Type 2 macro-library abstraction from verified winning programs.

        1. Canonicalizes winners via `canonicalize_program(..., use_egraph=True)`.
        2. Extracts recurring subtrees across winners, classifies `SemanticRole`, and
           registers reusable macro templates in `self.motif_library`.
        3. Emits validated `TYPE_2_COMPRESSIVE_ABSTRACTION` `DseChangeProposal` records
           (`claims_new_expressive_power=False`).
        4. Synthesizes new candidate `AlgIRProgram` bundles using the abstracted macros,
           verified by `validate_program`, `canonicalize_program(..., use_egraph=True)`,
           `verify_state_dependency`, and `validate_dse_change`, deduplicated by
           `program_sha256` and `canonical_program_hash`.
        """
        min_occ = require_int_not_bool(min_occurrences, "min_occurrences", min_value=1, max_value=100)
        max_macros = require_int_not_bool(max_new_macros, "max_new_macros", min_value=1, max_value=64)

        parsed_winners: list[tuple[AlgIRProgram, float]] = []
        for item in winners:
            if isinstance(item, DseCandidateBundle):
                prog, score = item.program, 1.0
            elif isinstance(item, tuple):
                prog, score = item[0], float(item[1])
            else:
                prog, score = item, 1.0
            validate_program(prog)
            canon_res = canonicalize_program(prog, use_egraph=True)
            parsed_winners.append((canon_res.canonical_program, score))

        if not parsed_winners:
            return {
                "motifs_discovered": [],
                "registered_macros": [],
                "proposals": [],
                "synthesized_candidates": [],
                "space_sha256": self._space_digest,
                "motif_library_size": self.motif_library.total_motifs(),
            }

        # Aggregate recurring subtrees across distinct winner hashes.
        buckets: dict[str, dict[str, Any]] = {}
        for prog, score in parsed_winners:
            phash = prog.structural_hash()
            for expr in (prog.m_expr, prog.v_expr, prog.delta_expr):
                for sub in _iter_subtrees(expr, min_nodes=min_nodes, max_nodes=max_nodes):
                    canon_sub = canonicalize_node(sub)
                    role = classify_subtree_role(canon_sub)
                    if role is None:
                        continue
                    chash = sha256_text(canon_sub.canonical_json())
                    slot = buckets.setdefault(
                        chash,
                        {
                            "role": role,
                            "node": canon_sub,
                            "sources": set(),
                            "scores": [],
                        },
                    )
                    slot["sources"].add(phash)
                    slot["scores"].append(score)

        # Also ingest all classified subtrees into the library for downstream composition.
        self.motif_library.ingest_programs(parsed_winners, min_nodes=min_nodes, max_nodes=max_nodes)

        recurring_motifs: list[TypedMotif] = []
        for chash, slot in buckets.items():
            sources = tuple(sorted(slot["sources"]))
            if len(sources) < min_occ:
                continue
            mean_score = sum(slot["scores"]) / max(1, len(slot["scores"]))
            motif = TypedMotif(
                role=slot["role"],
                node=slot["node"],
                structural_key=slot["node"].to_pretty(),
                canonical_hash=chash,
                score=float(mean_score),
                occurrence_count=len(sources),
                source_hashes=sources,
                macro_id=f"macro_{slot['role'].value}_{chash[:10]}",
            )
            recurring_motifs.append(motif)

        recurring_motifs.sort(key=lambda m: (m.occurrence_count, m.score, m.canonical_hash), reverse=True)
        selected_macros = recurring_motifs[:max_macros]

        registered_ids: list[str] = []
        abstraction_proposals: list[DseChangeProposal] = []
        for motif in selected_macros:
            mid = self.motif_library.register_macro(motif)
            registered_ids.append(mid)
            new_space_sha = sha256_canonical(
                {
                    "base_space": self._space_digest,
                    "macro_id": mid,
                    "motif_hash": motif.canonical_hash,
                    "change_type": DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION.value,
                }
            )
            prop = DseChangeProposal(
                proposal_id=f"{round_id}:compress:{mid}",
                change_type=DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION,
                description=(
                    f"Type-2 compressive macro abstraction {mid} ({motif.role.value}) "
                    f"recurring across {motif.occurrence_count} verified winners: {motif.structural_key}"
                ),
                claims_new_expressive_power=False,
                old_space_sha256=self._space_digest,
                new_space_sha256=new_space_sha,
            )
            validate_dse_change(prop)
            abstraction_proposals.append(prop)

        winner_progs = [p for p, _ in parsed_winners]
        seen_raw = {p.structural_hash() for p in winner_progs}
        seen_canon = set(seen_raw)
        synthesized = self.synthesize_compositional_candidates(
            winner_progs,
            round_id=round_id,
            seed=seed,
            n_candidates=max(4, min(12, len(selected_macros) * 2 + 2)),
            use_egraph=True,
            seen_raw_hashes=seen_raw,
            seen_canon_hashes=seen_canon,
        )

        return {
            "motifs_discovered": [
                {
                    "macro_id": m.macro_id,
                    "role": m.role.value,
                    "pretty": m.structural_key,
                    "canonical_hash": m.canonical_hash,
                    "occurrences": m.occurrence_count,
                    "score": round(m.score, 6),
                }
                for m in selected_macros
            ],
            "registered_macros": registered_ids,
            "proposals": abstraction_proposals,
            "synthesized_candidates": synthesized,
            "space_sha256": self._space_digest,
            "motif_library_size": self.motif_library.total_motifs(),
        }

    def propose_portfolio(
        self,
        *,
        round_id: str = "r1",
        seed: int = 0,
        include_base_portfolio: bool = True,
        n_compositional: int = 6,
        winners: Sequence[AlgIRProgram] = (),
    ) -> list[DseCandidateBundle]:
        """Emit a deduplicated, diverse AlgIR v2 portfolio extending beyond the fixed 7-item list."""
        specs: list[tuple[str, DseChangeType, str, AlgIRProgram, bool, str]] = []
        if include_base_portfolio:
            for suffix, ctype, desc, prog, promo in self._base_portfolio_specs():
                specs.append((suffix, ctype, desc, prog, promo, "base_macro"))
        for suffix, ctype, desc, prog, promo in _build_combinator_programs():
            specs.append((suffix, ctype, desc, prog, promo, "combinator_composition"))

        bundles: list[DseCandidateBundle] = []
        seen_raw: set[str] = set()
        seen_canon: set[str] = set()

        for suffix, ctype, desc, raw_prog, promo, src_kind in specs:
            raw_sha = raw_prog.structural_hash()
            if raw_sha in seen_raw:
                continue
            bundle = self._wrap_and_validate(
                proposal_id=f"{round_id}:{suffix}",
                raw_program=raw_prog,
                change_type=ctype,
                description=desc,
                is_promotion_candidate=promo,
                source_kind=src_kind,
                use_egraph=True,
            )
            if bundle.canonical_program_hash in seen_canon:
                continue
            seen_raw.add(bundle.program_sha256)
            seen_canon.add(bundle.canonical_program_hash)
            bundles.append(bundle)

        parent_pool = list(winners) if winners else [b.program for b in bundles[:7]]
        self.motif_library.ingest_programs(parent_pool)
        if n_compositional > 0:
            comp = self.synthesize_compositional_candidates(
                parent_pool,
                round_id=round_id,
                seed=seed,
                n_candidates=n_compositional,
                use_egraph=True,
                seen_raw_hashes=seen_raw,
                seen_canon_hashes=seen_canon,
            )
            bundles.extend(comp)

        return bundles

    def _validate_old_space_witness(
        self,
        ctype: DseChangeType,
        old_space_witness: Mapping[str, Any] | None,
    ) -> None:
        """Enforce mandatory, improving old-space witness proof for Type 3/4/5 changes."""
        if not isinstance(old_space_witness, Mapping) or not old_space_witness:
            raise DseClassificationError(
                f"{ctype.value} requires non-empty old_space_witness proof of old discovery space insufficiency"
            )
        required_keys = ("old_space_sha256", "old_space_best_loss", "new_candidate_loss", "insufficiency_verified")
        missing = [k for k in required_keys if k not in old_space_witness]
        if missing:
            raise DseClassificationError(
                f"{ctype.value} old_space_witness missing required fields: {missing}"
            )
        witness_space = old_space_witness["old_space_sha256"]
        if not isinstance(witness_space, str) or witness_space != self._space_digest:
            raise DseClassificationError(
                f"old_space_witness space hash mismatch: {witness_space!r} != {self._space_digest!r}"
            )
        if old_space_witness["insufficiency_verified"] is not True:
            raise DseClassificationError("old_space_witness requires insufficiency_verified=True")
        raw_old_l = old_space_witness["old_space_best_loss"]
        raw_new_l = old_space_witness["new_candidate_loss"]
        if isinstance(raw_old_l, bool) or not isinstance(raw_old_l, (int, float)):
            raise DseClassificationError("old_space_witness.old_space_best_loss must be numeric")
        if isinstance(raw_new_l, bool) or not isinstance(raw_new_l, (int, float)):
            raise DseClassificationError("old_space_witness.new_candidate_loss must be numeric")
        old_l = float(raw_old_l)
        new_l = float(raw_new_l)
        if not (math.isfinite(old_l) and math.isfinite(new_l)):
            raise DseClassificationError("old_space_witness loss bounds must be finite")
        if not (new_l < old_l):
            raise DseClassificationError(
                f"old_space_witness fails improvement proof: new_candidate_loss ({new_l}) >= old_space_best_loss ({old_l})"
            )

    def propose_dse_expansion(
        self,
        *,
        proposal_id: str,
        change_type: DseChangeType | str,
        description: str,
        claims_new_expressive_power: bool | None = None,
        candidate_program: AlgIRProgram | None = None,
        macro_templates: Sequence[TypedMotif] = (),
        certificate: CapabilityGapCertificate | None = None,
        independent_verification_ref: EvidencePointer | None = None,
        old_space_witness: Mapping[str, Any] | None = None,
        apply_space_update: bool = False,
        ledger: Any = None,
    ) -> DseChangeProposal:
        """Propose and verify a DSE space change under strict Type 1–5 + old-space witness rules."""
        require_non_empty_str(proposal_id, "proposal_id")
        require_non_empty_str(description, "description")
        ctype = change_type if isinstance(change_type, DseChangeType) else DseChangeType(change_type)
        non_expressive = {DseChangeType.TYPE_1_MACRO, DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION}

        if claims_new_expressive_power is None:
            claims_exp = ctype not in non_expressive
        else:
            claims_exp = bool(claims_new_expressive_power)

        if ctype not in non_expressive:
            self._validate_old_space_witness(ctype, old_space_witness)
            if not isinstance(certificate, CapabilityGapCertificate):
                raise DseClassificationError(
                    f"{ctype.value} requires a VCFE CapabilityGapCertificate alongside old_space_witness"
                )
            if not isinstance(independent_verification_ref, EvidencePointer):
                raise DseClassificationError(
                    f"{ctype.value} requires independent_verification_ref (EvidencePointer) against the old space"
                )
            eff_ledger = ledger if ledger is not None else self.ledger
            if eff_ledger is not None:
                trusted_roles = (
                    AuthorityRole.VERIFIER.value,
                    AuthorityRole.PROMOTION_GATE.value,
                    AuthorityRole.HOLDOUT_CUSTODIAN.value,
                )

                def _check_ptr_in_ledger(ptr: EvidencePointer, label: str, *, require_space_sha: bool) -> None:
                    if ptr.ledger_seq is None or ptr.ledger_event_sha256 is None:
                        raise TamperDetectedError(f"Type 3-5 expansion requires ledger-anchored {label}")
                    ev = eff_ledger.get_verified_event(int(ptr.ledger_seq), str(ptr.ledger_event_sha256))
                    if ev is None:
                        raise TamperDetectedError(f"{label} event missing or tampered in ledger")
                    if ev.get("actor_role") not in trusted_roles:
                        raise TamperDetectedError(f"Untrusted actor_role on {label}: {ev.get('actor_role')!r}")
                    ev_pl = ev.get("payload", {})
                    if not isinstance(ev_pl, Mapping):
                        raise TamperDetectedError(f"Malformed payload on {label} ledger event")
                    bound_shas = {ev_pl.get("artifact_sha256"), ev_pl.get("report_sha256"), ev_pl.get("sha256")}
                    if ptr.artifact_sha256 not in bound_shas:
                        raise TamperDetectedError(f"{label} artifact_sha256 not bound to ledger event")
                    if require_space_sha and ev_pl.get("old_space_sha256") != self._space_digest:
                        raise TamperDetectedError(f"{label} ledger event old_space_sha256 missing or mismatched")

                _check_ptr_in_ledger(independent_verification_ref, "independent_verification_ref", require_space_sha=True)
                _check_ptr_in_ledger(certificate.evidence_pointer, "certificate.evidence_pointer", require_space_sha=False)

        cand_hash: str | None = None
        if candidate_program is not None:
            validate_program(candidate_program)
            cand_hash = canonicalize_program(candidate_program, use_egraph=True).canonical_hash

        new_space_sha = sha256_canonical(
            {
                "base_space": self._space_digest,
                "proposal_id": proposal_id,
                "change_type": ctype.value,
                "candidate_hash": cand_hash,
                "macro_hashes": [m.canonical_hash for m in macro_templates],
                "witness": None if old_space_witness is None else dict(old_space_witness),
            }
        )
        proposal = DseChangeProposal(
            proposal_id=proposal_id,
            change_type=ctype,
            description=description,
            claims_new_expressive_power=claims_exp,
            old_space_sha256=self._space_digest,
            new_space_sha256=new_space_sha,
            vcfe_certificate_id=None if certificate is None else certificate.certificate_id,
            independent_verification_ref=independent_verification_ref,
        )
        validate_dse_change(proposal)
        self._expansion_proposals.append(proposal)
        if apply_space_update:
            self._space_history.append(
                {
                    "proposal_id": proposal.proposal_id,
                    "change_type": proposal.change_type.value,
                    "old_space_sha256": proposal.old_space_sha256,
                    "new_space_sha256": proposal.new_space_sha256,
                }
            )
            self._space_digest = proposal.new_space_sha256
        return proposal

    def validate_expressive_extension(
        self,
        *,
        proposal_id: str,
        raw_program: AlgIRProgram,
        change_type: DseChangeType | str,
        description: str,
        claims_new_expressive_power: bool,
        certificate: CapabilityGapCertificate | None = None,
        independent_verification_ref: EvidencePointer | None = None,
        old_space_witness: Mapping[str, Any] | None = None,
    ) -> DseCandidateBundle:
        """Strictly validate a DSE proposal claiming (or not claiming) new expressive power."""
        ctype = change_type if isinstance(change_type, DseChangeType) else DseChangeType(change_type)
        non_expressive = {DseChangeType.TYPE_1_MACRO, DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION}
        if ctype not in non_expressive:
            self._validate_old_space_witness(ctype, old_space_witness)
        return self._wrap_and_validate(
            proposal_id=proposal_id,
            raw_program=raw_program,
            change_type=ctype,
            description=description,
            claims_new_expressive_power=claims_new_expressive_power,
            vcfe_certificate_id=None if certificate is None else certificate.certificate_id,
            independent_verification_ref=independent_verification_ref,
        )


__all__ = [
    "CompositionalDseEngine",
    "CompositionalMotifLibrary",
    "DseCandidateBundle",
    "SemanticRole",
    "TypedMotif",
    "classify_subtree_role",
    "verify_state_dependency",
]
