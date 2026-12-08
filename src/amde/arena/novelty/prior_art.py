"""Layer 3: Prior-art comparison against canonical published optimizer families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Optional

from amde.v6.ir import AlgIRProgram, const_node, make_op_node, make_baseline_programs, var_node
from .canonicalization import (
    CanonicalStructureReport,
    analyze_canonical_structure,
    compute_ast_multiset_similarity,
)
from .semantic_fingerprints import (
    BehavioralFingerprint,
    compare_fingerprints,
    compute_behavioral_fingerprint,
)


@dataclass(frozen=True)
class PriorArtEntry:
    reference_id: str
    family_name: str
    citation: str
    program: AlgIRProgram
    structure: CanonicalStructureReport
    fingerprint: BehavioralFingerprint


@dataclass(frozen=True)
class PriorArtMatch:
    reference_id: str
    family_name: str
    citation: str
    exact_canonical_hash_match: bool
    exact_behavioral_hash_match: bool
    ast_exact_similarity: float
    ast_skeleton_similarity: float
    behavioral_similarity: float
    l2_distance: float
    combined_similarity: float


_KNOWN_CITATIONS: dict[str, str] = {
    "sgd": "Robbins & Monro (1951), Stochastic Approximation",
    "momentum": "Polyak (1964), Heavy Ball Momentum",
    "nesterov": "Nesterov (1983), Accelerated Gradient",
    "sign_sgd": "Bernstein et al. (2018), signSGD",
    "rmsprop": "Tieleman & Hinton (2012), RMSProp",
    "adagrad": "Duchi et al. (2011), Adaptive Subgradient Methods (AdaGrad)",
    "adam": "Kingma & Ba (2015), Adam: A Method for Stochastic Optimization",
    "adamw": "Loshchilov & Hutter (2019), Decoupled Weight Decay Regularization (AdamW)",
    "lion": "Chen et al. (2023), Symbolic Discovery of Optimization Algorithms (Lion)",
    "sophia_diagonal_clip_ref": "Liu et al. (2023), Sophia/Clipped Preconditioned Update (first-order proxy)",
    "decoupled_sign_wd_ref": "Loshchilov & Hutter / Sign-WD Hybrid Proxy",
    "adafactor_rms_ref": "Shazeer & Stern (2018), Adafactor RMS-Scaled Moment Update (first-order proxy)",
}


def _make_extra_prior_art_programs() -> dict[str, AlgIRProgram]:
    """Additional well-known first-order optimizer algebraic structures for prior-art coverage."""
    sophia_like = AlgIRProgram(
        m_expr=make_op_node("lerp", [var_node("m"), var_node("g"), const_node(0.1)]),
        v_expr=make_op_node("lerp", [var_node("v"), make_op_node("square", [var_node("g")]), const_node(0.01)]),
        delta_expr=make_op_node(
            "clip_unit",
            [
                make_op_node(
                    "div_pos",
                    [
                        var_node("m"),
                        make_op_node("add", [make_op_node("sqrt_abs", [var_node("v")]), const_node(0.01)]),
                    ],
                )
            ],
        ),
        name="sophia_diagonal_clip_ref",
    )
    decoupled_sign_wd = AlgIRProgram(
        m_expr=make_op_node("lerp", [var_node("m"), var_node("g"), const_node(0.15)]),
        v_expr=make_op_node("lerp", [var_node("v"), make_op_node("abs", [var_node("g")]), const_node(0.05)]),
        delta_expr=make_op_node(
            "add",
            [
                make_op_node("sign", [var_node("m")]),
                make_op_node("mul", [var_node("x"), const_node(0.01)]),
            ],
        ),
        name="decoupled_sign_wd_ref",
    )
    adafactor_rms = AlgIRProgram(
        m_expr=make_op_node("lerp", [var_node("m"), var_node("g"), const_node(0.1)]),
        v_expr=make_op_node("lerp", [var_node("v"), make_op_node("square", [var_node("g")]), const_node(0.2)]),
        delta_expr=make_op_node(
            "div_pos",
            [
                var_node("m"),
                make_op_node(
                    "max",
                    [make_op_node("rms_norm", [var_node("v")]), const_node(1e-3)],
                ),
            ],
        ),
        name="adafactor_rms_ref",
    )
    return {
        "sophia_diagonal_clip_ref": sophia_like,
        "decoupled_sign_wd_ref": decoupled_sign_wd,
        "adafactor_rms_ref": adafactor_rms,
    }


class PriorArtRegistry:
    """In-memory prior-art database for canonical & semantic novelty screening."""

    def __init__(self, entries: Optional[Iterable[PriorArtEntry]] = None) -> None:
        self._entries: dict[str, PriorArtEntry] = {}
        if entries is not None:
            for item in entries:
                self._entries[item.reference_id] = item

    def register(
        self,
        *,
        reference_id: str,
        family_name: str,
        citation: str,
        program: AlgIRProgram,
    ) -> PriorArtEntry:
        struct = analyze_canonical_structure(program)
        fp = compute_behavioral_fingerprint(struct.canonical_program)
        entry = PriorArtEntry(
            reference_id=reference_id,
            family_name=family_name,
            citation=citation,
            program=program,
            structure=struct,
            fingerprint=fp,
        )
        self._entries[reference_id] = entry
        return entry

    def entries(self) -> list[PriorArtEntry]:
        return list(self._entries.values())

    def match_program(self, program: AlgIRProgram) -> tuple[CanonicalStructureReport, BehavioralFingerprint, list[PriorArtMatch]]:
        struct = analyze_canonical_structure(program)
        fp = compute_behavioral_fingerprint(struct.canonical_program)
        matches: list[PriorArtMatch] = []
        for ref in self._entries.values():
            ast_exact = compute_ast_multiset_similarity(struct.tokens_exact, ref.structure.tokens_exact)
            ast_skel = compute_ast_multiset_similarity(struct.tokens_skeleton, ref.structure.tokens_skeleton)
            beh_cmp = compare_fingerprints(fp, ref.fingerprint)
            exact_canon = struct.canonical_structural_hash == ref.structure.canonical_structural_hash
            exact_beh = bool(beh_cmp["exact_behavioral_hash_match"] >= 1.0)
            beh_sim = float(beh_cmp["behavioral_similarity"])
            combined = max(ast_exact, 0.55 * ast_skel + 0.45 * beh_sim)
            if exact_canon or exact_beh:
                combined = 1.0
            matches.append(
                PriorArtMatch(
                    reference_id=ref.reference_id,
                    family_name=ref.family_name,
                    citation=ref.citation,
                    exact_canonical_hash_match=exact_canon,
                    exact_behavioral_hash_match=exact_beh,
                    ast_exact_similarity=round(ast_exact, 6),
                    ast_skeleton_similarity=round(ast_skel, 6),
                    behavioral_similarity=round(beh_sim, 6),
                    l2_distance=float(beh_cmp["l2_distance"]),
                    combined_similarity=round(min(1.0, combined), 6),
                )
            )
        matches.sort(key=lambda m: (-m.combined_similarity, -m.behavioral_similarity, m.reference_id))
        return struct, fp, matches


def build_default_prior_art_registry(
    extra_programs: Optional[Mapping[str, AlgIRProgram]] = None,
) -> PriorArtRegistry:
    reg = PriorArtRegistry()
    combined: dict[str, AlgIRProgram] = {}
    combined.update(make_baseline_programs())
    combined.update(_make_extra_prior_art_programs())
    if extra_programs:
        combined.update(extra_programs)
    for name, prog in sorted(combined.items()):
        reg.register(
            reference_id=name,
            family_name=name,
            citation=_KNOWN_CITATIONS.get(name, f"AMDE Reference Optimizer Baseline ({name})"),
            program=prog,
        )
    return reg
