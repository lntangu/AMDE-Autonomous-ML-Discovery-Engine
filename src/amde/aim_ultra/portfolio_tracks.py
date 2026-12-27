"""Concrete Portfolio Tracks (PORT-001..005) with backward-compatible ALG-002 re-exports.

Implements concrete, non-stub, deterministically seeded research tracks with
`ResearchTrackContract` metadata and component ablation hooks:
- `SgNnePortfolioTrack` (`SG-NNE`, `SgNneContract`)
- `CeOceArchiveTrack` (`CE-OCE`, `CeOceContract`)
- `WsCpsTrack` (`WS-CPS`, `WsCpsContract`)
- `MetaSearchEvolutionTrack` (`META-SEARCH`, `MetaSearchEvolutionContract`)
- `TestTimeAdaptationTrack` (`TTA`, `TestTimeAdaptationContract`)

`SolverArm` and `MultiDomainAlgorithmPortfolio` (`ALG-002`) are defined canonically
in `amde.aim_ultra.alg_portfolio` and re-exported here for backward compatibility.

Strict authority boundary: ALL portfolio tracks and solvers are strictly
advisory (`advisory_only=True`, `can_certify=False`, `can_promote=False`).
Only `IndependentVerificationAuthority` certifies candidate programs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import random
from typing import Any, Callable, Mapping, Sequence

_logger = logging.getLogger(__name__)

import numpy as np

from amde.research.statistics import (  # noqa: F401 - preserved for backward-compatible module namespace
    add_rejections,
    bootstrap_mean_ci,
    holm_bonferroni,
    paired_sign_flip,
)

from .alg_portfolio import (
    MultiDomainAlgorithmPortfolio,
    SolverArm,
    _default_damped_newton_solver,
    _default_projected_subgrad_solver,
)

from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    DataLeakageError,
    ExperimentProtocolError,
    SCHEMA_VERSION,
    SplitRole,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    sha256_canonical,
)
from .interfaces import (
    CeOceContract,
    MetaSearchEvolutionContract,
    ResearchTrackContract,
    SgNneContract,
    TestTimeAdaptationContract,
    WsCpsContract,
    default_research_tracks,
)
from .ir import (
    AlgIRNode,
    AlgIRProgram,
    IRType,
    MAX_DEPTH,
    MAX_TOTAL_NODES,
    canonicalize_node,
    canonicalize_program,
    const_node,
    make_adam_like_program,
    make_momentum_program,
    make_sgd_program,
    make_sign_momentum_program,
    op_node,
    validate_program,
    var_node,
)

_FORBIDDEN_SYNTHESIS_SPLITS: frozenset[str] = frozenset(
    {
        SplitRole.SEALED_HOLDOUT.value,
        SplitRole.OOD_GENERATOR_HOLDOUT.value,
        SplitRole.VALIDATION.value,
    }
)


def _normalize_split_role(raw: Any) -> str:
    """Normalize SplitRole enum or string (including Python 3.11+ 'SplitRole.X' repr) to uppercase value."""
    if isinstance(raw, SplitRole):
        return raw.value
    text = str(raw).strip()
    if text.startswith("SplitRole."):
        text = text[len("SplitRole.") :]
    return text.upper()


# ---------------------------------------------------------------------------
# Shared AlgIR composition & ablation utilities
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


def verify_algir_state_dependency(program: AlgIRProgram) -> dict[str, Any]:
    """Verify live register dependency flow across (m_expr -> v_expr -> delta_expr)."""
    v_vars = _collect_vars(program.v_expr)
    d_vars = _collect_vars(program.delta_expr)

    d_uses_g = "g" in d_vars
    d_uses_m = "m" in d_vars
    d_uses_v = "v" in d_vars
    v_uses_m = "m" in v_vars

    m_live = d_uses_m or (v_uses_m and d_uses_v)
    v_live = d_uses_v
    m_trivial = program.m_expr.op in ("const", "var") and program.m_expr.node_count() <= 1
    v_trivial = program.v_expr.op in ("const", "var") and program.v_expr.node_count() <= 1

    dead_m = (not m_trivial) and (not m_live)
    dead_v = (not v_trivial) and (not v_live)
    uses_signal = d_uses_g or m_live or v_live
    return {
        "m_live": bool(m_live),
        "v_live": bool(v_live),
        "dead_m": bool(dead_m),
        "dead_v": bool(dead_v),
        "uses_coupled_m_v": bool(d_uses_m and d_uses_v),
        "valid_dependency_flow": bool(uses_signal and not dead_m and not dead_v),
    }


def _classify_motif_role(node: AlgIRNode) -> str | None:
    ops = _collect_ops(node)
    vrs = _collect_vars(node)
    cnt = node.node_count()
    if cnt < 2 or cnt > 14 or node.depth() > 5:
        return None
    if node.ir_type == IRType.SCALAR:
        if ops & {"rms_norm", "mean_abs", "max_abs", "mean_dot", "exp_neg"} or (vrs & {"gn", "xn", "t"}):
            return "step_scaler"
        return None
    if ("lerp" in ops or ("add" in ops and "mul" in ops)) and (vrs & {"m", "v"}):
        return "state_decay"
    if ops & {"div_pos", "rsqrt_safe", "sqrt_abs"}:
        return "preconditioner"
    if ops & {"tanh", "softsign", "sign", "clip_unit", "clip_sym"} and (vrs & {"g", "m"}):
        return "gradient_transform"
    return None


def _iter_algir_subtrees(node: AlgIRNode, *, min_nodes: int = 2, max_nodes: int = 10) -> list[AlgIRNode]:
    out: list[AlgIRNode] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        cnt = cur.node_count()
        if min_nodes <= cnt <= max_nodes and cur.depth() <= MAX_DEPTH:
            out.append(cur)
        stack.extend(cur.args)
    return out


def _safe_validate_canonicalize(program: AlgIRProgram) -> AlgIRProgram | None:
    try:
        validate_program(program)
        canon = canonicalize_program(program).canonical_program
        validate_program(canon)
        dep = verify_algir_state_dependency(canon)
        if not dep["valid_dependency_flow"]:
            return None
        return canon
    except Exception:
        return None


def _vector_to_algir(vec: Sequence[float], *, name: str) -> AlgIRProgram:
    """Decode a bounded 6-D parameter vector into a valid typed AlgIR optimizer."""
    v = [float(x) for x in vec]
    while len(v) < 6:
        v.append(0.0)
    beta1 = max(0.0, min(0.97, 0.5 + 0.45 * math.tanh(v[0])))
    beta2 = max(0.0, min(0.995, 0.5 + 0.49 * math.tanh(v[1])))
    nonlin_gate = math.tanh(v[2])
    precond_mix = 0.5 * (1.0 + math.tanh(v[3]))
    gain = max(0.2, min(2.5, math.exp(0.6 * math.tanh(v[4]))))
    clip_gate = math.tanh(v[5])

    g = var_node("g")
    m = var_node("m")
    vv = var_node("v")
    m_expr = op_node("lerp", g, m, const_node(round(beta1, 4))) if beta1 > 0.05 else g

    if nonlin_gate > 0.35:
        shaped = op_node("tanh", m_expr if beta1 > 0.05 else g)
    elif nonlin_gate < -0.35:
        shaped = op_node("softsign", m_expr if beta1 > 0.05 else g)
    else:
        shaped = m if beta1 > 0.05 else g

    if beta2 > 0.15 and precond_mix > 0.35:
        v_expr = op_node("lerp", op_node("square", g), vv, const_node(round(beta2, 4)))
        precond = op_node("mul", shaped, op_node("rsqrt_safe", vv))
        if precond_mix < 0.75:
            delta_core = op_node("lerp", shaped, precond, const_node(round(precond_mix, 4)))
        else:
            delta_core = precond
    else:
        v_expr = vv
        delta_core = shaped

    if clip_gate > 0.3:
        delta_core = op_node("clip_unit", delta_core)
    if abs(gain - 1.0) > 0.05:
        delta_core = op_node("mul", const_node(round(gain, 4)), delta_core)

    raw = AlgIRProgram(name=name, m_expr=m_expr, v_expr=v_expr, delta_expr=delta_core)
    canon = _safe_validate_canonicalize(raw)
    if canon is None:
        return canonicalize_program(make_momentum_program(beta=round(beta1, 4))).canonical_program
    return canon


class _TrackAblationMixin:
    """Shared metadata and component-ablation hooks for PORT-001..005 tracks."""

    advisory_only: bool = True
    can_certify: bool = False
    can_promote: bool = False

    def _init_track(self, track_id: str, ablated_components: Sequence[str] = ()) -> None:
        contracts = {t.track_id: t for t in default_research_tracks()}
        if track_id not in contracts:
            raise ValueError(f"Unknown ResearchTrackContract id: {track_id!r}")
        self.track_contract: ResearchTrackContract = contracts[track_id]
        allowed = set(self.track_contract.required_ablation_components)
        unknown = set(ablated_components) - allowed
        if unknown:
            raise ValueError(f"Unknown ablation components for {track_id}: {sorted(unknown)}")
        self._ablated: set[str] = set(ablated_components)

    def set_ablation(self, component: str, *, enabled: bool) -> None:
        if component not in self.track_contract.required_ablation_components:
            raise ValueError(f"Unknown component {component!r} for track {self.track_contract.track_id}")
        if enabled:
            self._ablated.discard(component)
        else:
            self._ablated.add(component)

    def is_enabled(self, component: str) -> bool:
        return component not in self._ablated

    def ablated_components(self) -> tuple[str, ...]:
        return tuple(sorted(self._ablated))

    def ablation_state(self) -> dict[str, Any]:
        return {
            "track_id": self.track_contract.track_id,
            "baseline_arm": self.track_contract.baseline_arm,
            "enabled_components": [
                c for c in self.track_contract.required_ablation_components if c not in self._ablated
            ],
            "ablated_components": sorted(self._ablated),
            "advisory_only": True,
        }


# ---------------------------------------------------------------------------
# 1. PORT-001: SG-NNE (Surrogate-Guided Neural/Nonlinear Neuroevolution)
# ---------------------------------------------------------------------------


class SgNnePortfolioTrack(_TrackAblationMixin):
    """Implements `SgNneContract`: surrogate-guided novelty neuroevolution."""

    def __init__(
        self,
        *,
        vector_dim: int = 6,
        archive_capacity: int = 256,
        ablated_components: Sequence[str] = (),
    ) -> None:
        self._init_track("SG-NNE", ablated_components)
        self.vector_dim = require_int_not_bool(vector_dim, "vector_dim", min_value=3, max_value=32)
        self.archive_capacity = require_int_not_bool(archive_capacity, "archive_capacity", min_value=8, max_value=2048)
        self._novelty_archive: deque[tuple[float, ...]] = deque(maxlen=self.archive_capacity)
        self._obs_vectors: deque[tuple[tuple[float, ...], float]] = deque(maxlen=self.archive_capacity)

    def observe_vector(self, vector: Sequence[float], score: float) -> None:
        require_finite_float(score, "score")
        vec = tuple(round(float(x), 6) for x in vector[: self.vector_dim])
        self._obs_vectors.append((vec, float(score)))
        if self.is_enabled("novelty_archive"):
            self._novelty_archive.append(vec)

    def _novelty_score(self, vec: Sequence[float]) -> float:
        if not self.is_enabled("novelty_archive") or not self._novelty_archive:
            return 0.0
        v = np.asarray(vec, dtype=np.float64)
        dists = sorted(float(np.linalg.norm(v - np.asarray(a, dtype=np.float64))) for a in self._novelty_archive)
        k = min(5, len(dists))
        return sum(dists[:k]) / float(k)

    def _surrogate_score(self, vec: Sequence[float], ext_surrogate: Any = None) -> float:
        if not self.is_enabled("surrogate"):
            return 0.0
        if ext_surrogate is not None and hasattr(ext_surrogate, "predict_from_features"):
            # Use external surrogate only if vector length matches; otherwise internal kNN ridge.
            try:
                arr = np.asarray(vec, dtype=np.float64)
                if arr.shape == (14,):
                    pred = ext_surrogate.predict_from_features(arr)
                    return float(pred.predicted_score) + 0.5 * float(pred.uncertainty_std)
            except Exception as exc:
                _logger.debug("External surrogate prediction failed; falling back to kNN ridge: %s", exc)
        if not self._obs_vectors:
            return 0.0
        v = np.asarray(vec, dtype=np.float64)
        weights = []
        vals = []
        for obs_v, sc in self._obs_vectors:
            ov = np.asarray(obs_v, dtype=np.float64)
            d2 = float(np.sum((v[: len(ov)] - ov) ** 2))
            w = math.exp(-0.5 * d2)
            weights.append(w)
            vals.append(sc)
        tot = sum(weights)
        if tot <= 1e-12:
            return 0.0
        mean_sc = sum(w * s for w, s in zip(weights, vals)) / tot
        local_unc = 1.0 / math.sqrt(1.0 + tot)
        return mean_sc + 0.35 * local_unc

    def step(self, state: Mapping[str, Any], *, seed: int) -> dict[str, Any]:
        rng = random.Random(int(seed))
        n_proposals = int(state.get("n_proposals", 4))
        n_proposals = max(1, min(16, n_proposals))
        ext_surrogate = state.get("surrogate") or state.get("world_model")

        # Ingest optional history records from state.
        for rec in state.get("history", ()):
            if isinstance(rec, Mapping) and "vector" in rec and "score" in rec:
                if math.isfinite(float(rec["score"])):
                    self.observe_vector(rec["vector"], float(rec["score"]))

        # Build parent pool from state population or canonical seeds.
        parents: list[tuple[str, list[float], float]] = []
        for idx, item in enumerate(state.get("population", ())):
            if isinstance(item, Mapping) and "vector" in item:
                vec = [float(x) for x in item["vector"][: self.vector_dim]]
                while len(vec) < self.vector_dim:
                    vec.append(0.0)
                parents.append((str(item.get("candidate_id", f"pop_{idx}")), vec, float(item.get("score", 0.0))))
        if not parents:
            parents = [
                ("seed_mom", [0.8, -0.5, 0.0, -0.5, 0.0, -0.5][: self.vector_dim], 0.2),
                ("seed_adam", [0.8, 1.4, 0.0, 1.2, 0.2, -0.5][: self.vector_dim], 0.4),
                ("seed_tanh", [0.7, 0.2, 1.0, 0.4, 0.1, 0.6][: self.vector_dim], 0.3),
            ]
        parents.sort(key=lambda p: (-p[2], p[0]))

        pool_size = max(n_proposals * 3, 9)
        candidates: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for idx in range(pool_size):
            pid, pvec, _ = parents[idx % min(len(parents), 3)]
            sigma = 0.25 if self.is_enabled("surrogate") else 0.45
            mutated = [
                round(max(-2.5, min(2.5, x + rng.gauss(0.0, sigma))), 6)
                for x in pvec
            ]
            prog = _vector_to_algir(mutated, name=f"sgnne_s{seed}_{idx}")
            ph = prog.structural_hash()
            if self.is_enabled("novelty_archive") and ph in seen_hashes:
                continue
            seen_hashes.add(ph)
            nov = self._novelty_score(mutated)
            sur = self._surrogate_score(mutated, ext_surrogate=ext_surrogate)
            acq = (sur if self.is_enabled("surrogate") else 0.0) + (0.3 * nov if self.is_enabled("novelty_archive") else 0.0)
            candidates.append(
                {
                    "proposal_id": f"sgnne:{seed}:{idx}",
                    "parent_id": pid,
                    "vector": mutated,
                    "program_name": prog.name,
                    "program_hash": ph,
                    "program_dict": prog.to_dict(include_metadata=False),
                    "surrogate_score": round(sur, 6),
                    "novelty_score": round(nov, 6),
                    "acquisition_score": round(acq, 6),
                }
            )

        if self.is_enabled("surrogate") or self.is_enabled("novelty_archive"):
            candidates.sort(key=lambda c: (-c["acquisition_score"], c["proposal_id"]))
        else:
            rng.shuffle(candidates)

        selected = candidates[:n_proposals]
        if self.is_enabled("novelty_archive"):
            for item in selected:
                self._novelty_archive.append(tuple(item["vector"]))

        return {
            "track_id": self.track_contract.track_id,
            "proposals": selected,
            "archive_size": len(self._novelty_archive),
            "ablated_components": list(self.ablated_components()),
            "advisory_only": True,
        }

    def propose_programs(self, state: Mapping[str, Any], *, seed: int) -> list[AlgIRProgram]:
        res = self.step(state, seed=seed)
        return [AlgIRProgram.from_dict(p["program_dict"]) for p in res["proposals"]]


# ---------------------------------------------------------------------------
# 2. PORT-002: CE-OCE (Counterexample-Driven Open-Ended MAP-Elites Archive)
# ---------------------------------------------------------------------------


@dataclass
class _QdArchiveItem:
    program: AlgIRProgram
    program_hash: str
    fitness: float
    descriptor: tuple[float, float, float, float]
    niche: tuple[int, int, int, int]
    generation: int
    operator: str
    parent_hash: str | None = None
    curiosity: float = 1.0
    selected_count: int = 0


class CeOceArchiveTrack(_TrackAblationMixin):
    """Implements `CeOceContract`: 4D MAP-Elites archive + counterexample-guided stepping stones."""

    def __init__(
        self,
        *,
        shape: tuple[int, int, int, int] = (4, 4, 3, 3),
        ablated_components: Sequence[str] = (),
    ) -> None:
        self._init_track("CE-OCE", ablated_components)
        self.shape = shape
        self.niches: dict[tuple[int, int, int, int], _QdArchiveItem] = {}
        self.best_item: _QdArchiveItem | None = None
        self.total_insertions = 0
        self.total_improvements = 0

    @staticmethod
    def compute_descriptor(program: AlgIRProgram) -> tuple[float, float, float, float]:
        m_ops = _collect_ops(program.m_expr)
        v_ops = _collect_ops(program.v_expr)
        d_ops = _collect_ops(program.delta_expr)
        all_ops = m_ops | v_ops | d_ops

        mom_rel = 0.0
        if "m" in _collect_vars(program.delta_expr):
            mom_rel += 0.5
        if "lerp" in m_ops:
            mom_rel += 0.5

        precond = 0.0
        if program.v_expr.op != "var":
            precond += 0.4
        if all_ops & {"rsqrt_safe", "div_pos", "sqrt_abs"}:
            precond += 0.6

        nonlin_hits = len(all_ops & {"sign", "tanh", "softsign", "clip_unit", "clip_sym", "exp_neg", "log1p_abs"})
        nonlin = min(1.0, nonlin_hits / 3.0)
        complexity = min(1.0, float(program.total_nodes()) / 28.0)
        return (
            min(1.0, max(0.0, mom_rel)),
            min(1.0, max(0.0, precond)),
            min(1.0, max(0.0, nonlin)),
            min(1.0, max(0.0, complexity)),
        )

    def descriptor_to_niche(self, desc: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
        coords = []
        for val, bins in zip(desc, self.shape):
            clamped = min(0.999999, max(0.0, float(val)))
            coords.append(min(bins - 1, int(clamped * bins + 1e-6)))
        return (coords[0], coords[1], coords[2], coords[3])

    def observe_elite(
        self,
        program: AlgIRProgram,
        fitness: float,
        *,
        generation: int = 0,
        operator: str = "observed",
        parent_hash: str | None = None,
    ) -> tuple[bool, bool]:
        require_finite_float(fitness, "fitness")
        canon = _safe_validate_canonicalize(program)
        if canon is None:
            return False, False
        ph = canon.structural_hash()
        desc = self.compute_descriptor(canon)
        niche = self.descriptor_to_niche(desc)
        item = _QdArchiveItem(
            program=canon,
            program_hash=ph,
            fitness=float(fitness),
            descriptor=desc,
            niche=niche,
            generation=int(generation),
            operator=operator,
            parent_hash=parent_hash,
        )
        existing = self.niches.get(niche)
        inserted = False
        if existing is None:
            self.niches[niche] = item
            self.total_insertions += 1
            inserted = True
        elif item.fitness > existing.fitness + 1e-12 or (
            abs(item.fitness - existing.fitness) <= 1e-12 and item.program.total_nodes() < existing.program.total_nodes()
        ):
            self.niches[niche] = item
            self.total_improvements += 1
            inserted = True

        improved_best = False
        if self.best_item is None or item.fitness > self.best_item.fitness + 1e-12:
            self.best_item = item
            improved_best = True
        return inserted, improved_best

    def _ensure_seeded(self) -> None:
        if self.niches:
            return
        seeds = [
            (make_sgd_program(), 0.10, "seed_sgd"),
            (make_momentum_program(beta=0.85), 0.25, "seed_mom"),
            (make_adam_like_program(beta1=0.9, beta2=0.999), 0.35, "seed_adam"),
            (make_sign_momentum_program(beta=0.9), 0.28, "seed_sign"),
        ]
        for prog, fit, op in seeds:
            self.observe_elite(prog, fit, generation=0, operator=op)

    def _mutate_stepping_stone(
        self,
        parent: AlgIRProgram,
        rng: random.Random,
        *,
        counterexample_tags: Sequence[str],
        idx: int,
    ) -> tuple[AlgIRProgram | None, str | None]:
        g = var_node("g")
        m = var_node("m")
        v = var_node("v")
        m_expr = parent.m_expr
        v_expr = parent.v_expr
        d_expr = parent.delta_expr
        targeted: str | None = None

        if self.is_enabled("counterexample_gen") and counterexample_tags:
            tag = counterexample_tags[idx % len(counterexample_tags)].lower()
            if any(k in tag for k in ("diverg", "oscillat", "non_smooth", "huber")):
                targeted = tag
                d_expr = op_node("clip_unit", op_node("softsign", d_expr))
            elif any(k in tag for k in ("ill_cond", "anisotrop", "rosenbrock", "coupled")):
                targeted = tag
                beta2 = round(rng.uniform(0.85, 0.98), 3)
                v_expr = op_node("lerp", op_node("square", g), v, const_node(beta2))
                base = m if "m" in _collect_vars(parent.delta_expr) else g
                d_expr = op_node("mul", base, op_node("rsqrt_safe", v))
            elif any(k in tag for k in ("noisy", "stochastic")):
                targeted = tag
                beta1 = round(rng.uniform(0.85, 0.95), 3)
                m_expr = op_node("lerp", g, m, const_node(beta1))
                d_expr = op_node("tanh", m)

        mode = rng.randrange(4) if targeted is None else 3
        if mode == 0:
            beta1 = round(rng.uniform(0.65, 0.95), 3)
            m_expr = op_node("lerp", g, m, const_node(beta1))
            if "m" not in _collect_vars(d_expr):
                d_expr = op_node("lerp", d_expr, m, const_node(0.6))
        elif mode == 1:
            op_choice = rng.choice(("tanh", "softsign", "clip_unit"))
            d_expr = op_node(op_choice, d_expr)
        elif mode == 2:
            beta2 = round(rng.uniform(0.85, 0.99), 3)
            v_expr = op_node("lerp", op_node("square", g), v, const_node(beta2))
            base = m if "m" in _collect_vars(d_expr) else g
            d_expr = op_node("mul", base, op_node("rsqrt_safe", v))
        elif targeted is None:
            scale = round(rng.uniform(0.6, 1.4), 3)
            d_expr = op_node("mul", const_node(scale), d_expr)

        raw = AlgIRProgram(name=f"ceoce_{idx}", m_expr=m_expr, v_expr=v_expr, delta_expr=d_expr)
        return _safe_validate_canonicalize(raw), targeted

    def propose_open_ended(self, archive_summary: Mapping[str, Any], *, seed: int) -> dict[str, Any]:
        rng = random.Random(int(seed))
        for ent in archive_summary.get("entries", ()):
            if isinstance(ent, Mapping) and "program_dict" in ent and "fitness" in ent:
                try:
                    prog = AlgIRProgram.from_dict(ent["program_dict"])
                    self.observe_elite(prog, float(ent["fitness"]), operator="external_ingest")
                except Exception as exc:
                    _logger.debug("Skipping invalid archive entry in propose_open_ended: %s", exc)
                    continue
        self._ensure_seeded()

        n_proposals = max(1, min(16, int(archive_summary.get("n_proposals", 4))))
        raw_ce = archive_summary.get("counterexamples", ())
        ce_tags = [str(c.get("error_type", c.get("task_family", c)) if isinstance(c, Mapping) else c) for c in raw_ce]
        existing_hashes = {item.program_hash for item in self.niches.values()}
        items = list(self.niches.values())

        proposals: list[dict[str, Any]] = []
        seen_batch: set[str] = set()
        attempts = 0
        while len(proposals) < n_proposals and attempts < n_proposals * 5:
            idx = attempts
            attempts += 1
            if self.is_enabled("frontier_filter"):
                weights = [max(0.05, it.curiosity) * (1.0 / (1.0 + it.selected_count)) for it in items]
                parent = rng.choices(items, weights=weights, k=1)[0]
            else:
                parent = rng.choice(items)
            parent.selected_count += 1
            cand, targeted = self._mutate_stepping_stone(
                parent.program, rng, counterexample_tags=ce_tags, idx=idx
            )
            if cand is None:
                continue
            ph = cand.structural_hash()
            if self.is_enabled("frontier_filter") and (ph in existing_hashes or ph in seen_batch):
                continue
            seen_batch.add(ph)
            desc = self.compute_descriptor(cand)
            niche = self.descriptor_to_niche(desc)
            proposals.append(
                {
                    "proposal_id": f"ceoce:{seed}:{len(proposals)}",
                    "program_name": cand.name,
                    "program_hash": ph,
                    "program_dict": cand.to_dict(include_metadata=False),
                    "descriptor": list(desc),
                    "niche": list(niche),
                    "is_new_niche": niche not in self.niches,
                    "parent_hash": parent.program_hash,
                    "targeted_counterexample": targeted,
                }
            )

        cap = math.prod(self.shape)
        return {
            "track_id": self.track_contract.track_id,
            "proposals": proposals,
            "occupied_niches": len(self.niches),
            "coverage": round(len(self.niches) / float(cap), 6),
            "qd_score": round(sum(max(0.0, it.fitness) for it in self.niches.values()), 6),
            "ablated_components": list(self.ablated_components()),
            "advisory_only": True,
        }

    def propose_programs(self, archive_summary: Mapping[str, Any], *, seed: int) -> list[AlgIRProgram]:
        res = self.propose_open_ended(archive_summary, seed=seed)
        return [AlgIRProgram.from_dict(p["program_dict"]) for p in res["proposals"]]


# ---------------------------------------------------------------------------
# 3. PORT-003: WS-CPS (Wake-Sleep Compositional Program Synthesis & Warm-Start)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompressedMotif:
    motif_hash: str
    role: str
    ir_type: IRType
    node_dict: dict[str, Any]
    family_count: int
    mean_score: float
    utility_score: float
    source_families: tuple[str, ...]


class WsCpsTrack(_TrackAblationMixin):
    """Implements reconciled `WsCpsContract`: wake/sleep motif compression + warm-start transfer."""

    def __init__(
        self,
        *,
        max_motifs: int = 24,
        ablated_components: Sequence[str] = (),
    ) -> None:
        self._init_track("WS-CPS", ablated_components)
        self.max_motifs = require_int_not_bool(max_motifs, "max_motifs", min_value=2, max_value=128)
        self._motifs: list[CompressedMotif] = []
        self._sleep_runs: int = 0
        self._warm_starts: int = 0

    def motifs(self) -> tuple[CompressedMotif, ...]:
        return tuple(self._motifs)

    def _validate_trajectory_split(self, traj: Mapping[str, Any]) -> tuple[bool, str | None]:
        split_val = _normalize_split_role(traj.get("split_role", SplitRole.TRAIN.value))
        if split_val in _FORBIDDEN_SYNTHESIS_SPLITS:
            raise DataLeakageError(f"WS-CPS refused trajectory from forbidden split {split_val!r}")
        if not bool(traj.get("verified", True)):
            return False, None
        return True, str(traj.get("generator_family", "unknown"))

    def sleep_compress(self, trajectories: Sequence[Mapping[str, Any]], *, max_motifs: int = 24) -> dict[str, Any]:
        """Sleep phase: extract canonical typed sub-DAG motifs from verified TRAIN trajectories."""
        self._sleep_runs += 1
        cap = min(self.max_motifs, max(1, int(max_motifs)))
        if not self.is_enabled("sleep_compression"):
            return {
                "track_id": self.track_contract.track_id,
                "sleep_runs": self._sleep_runs,
                "extracted_count": len(self._motifs),
                "skipped_reason": "sleep_compression_ablated",
                "advisory_only": True,
            }

        buckets: dict[str, dict[str, Any]] = {}
        rejected_unverified = 0
        for traj in trajectories:
            if not isinstance(traj, Mapping):
                continue
            ok, fam = self._validate_trajectory_split(traj)
            if not ok:
                rejected_unverified += 1
                continue
            raw_prog = traj.get("program_dict") or traj.get("program")
            if raw_prog is None:
                continue
            try:
                prog = raw_prog if isinstance(raw_prog, AlgIRProgram) else AlgIRProgram.from_dict(raw_prog)
                score = float(traj.get("score", traj.get("improvement_score", 0.1)))
                if not math.isfinite(score):
                    continue
            except Exception as exc:
                _logger.debug("Skipping malformed trajectory in motif abstraction: %s", exc)
                continue

            for expr in (prog.m_expr, prog.v_expr, prog.delta_expr):
                for sub in _iter_algir_subtrees(expr, min_nodes=2, max_nodes=10):
                    canon = canonicalize_node(sub)
                    if canon.node_count() < 2 or canon.depth() > 5:
                        continue
                    role = _classify_motif_role(canon)
                    if self.is_enabled("type_filter") and role is None:
                        continue
                    role_name = role or ("scalar_expr" if canon.ir_type == IRType.SCALAR else "vec_expr")
                    m_json = canon.canonical_json()
                    slot = buckets.setdefault(
                        m_json,
                        {
                            "node": canon,
                            "role": role_name,
                            "families": set(),
                            "scores": [],
                        },
                    )
                    slot["families"].add(fam or "unknown")
                    slot["scores"].append(score)

        extracted: list[CompressedMotif] = []
        for m_json, slot in buckets.items():
            fams = slot["families"]
            scores = slot["scores"]
            if len(scores) < 1:
                continue
            mean_sc = sum(scores) / len(scores)
            util = (len(fams) + 0.35 * len(scores)) * max(0.05, mean_sc + 0.1)
            node: AlgIRNode = slot["node"]
            extracted.append(
                CompressedMotif(
                    motif_hash=sha256_canonical({"motif": m_json})[:16],
                    role=str(slot["role"]),
                    ir_type=node.ir_type,
                    node_dict=node.to_dict(),
                    family_count=len(fams),
                    mean_score=round(mean_sc, 6),
                    utility_score=round(util, 6),
                    source_families=tuple(sorted(fams)[:6]),
                )
            )

        extracted.sort(key=lambda m: (-m.utility_score, -m.mean_score, m.motif_hash))
        self._motifs = extracted[:cap]
        return {
            "track_id": self.track_contract.track_id,
            "sleep_runs": self._sleep_runs,
            "extracted_count": len(self._motifs),
            "rejected_unverified": rejected_unverified,
            "motif_roles": sorted({m.role for m in self._motifs}),
            "advisory_only": True,
        }

    def warm_start(self, target_task_fp: str, memory_summary: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Wake phase: synthesize type-checked warm-start programs from motifs & verified memory."""
        require_non_empty_str(target_task_fp, "target_task_fp")
        self._warm_starts += 1
        n_out = max(1, min(12, int(memory_summary.get("n_proposals", 4))))
        target_family = str(memory_summary.get("task_family", ""))

        if not self.is_enabled("motif_retrieval"):
            sgd = canonicalize_program(make_sgd_program()).canonical_program
            return [
                {
                    "proposal_id": f"wscps:cold:{target_task_fp[:8]}",
                    "program_name": sgd.name,
                    "program_hash": sgd.structural_hash(),
                    "program_dict": sgd.to_dict(include_metadata=False),
                    "source": "cold_start_ablated",
                    "motif_hashes": [],
                    "similarity_score": 0.0,
                    "type_checked": True,
                }
            ]

        proposals: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()

        # 1) Compose programs from extracted wake-sleep motifs.
        decay_motifs = [m for m in self._motifs if m.role == "state_decay" and m.ir_type == IRType.VEC]
        precond_motifs = [m for m in self._motifs if m.role == "preconditioner" and m.ir_type == IRType.VEC]
        grad_motifs = [m for m in self._motifs if m.role == "gradient_transform" and m.ir_type == IRType.VEC]

        for idx, dm in enumerate(decay_motifs[:3]):
            dm_node = AlgIRNode.from_dict(dm.node_dict)
            dm_vars = _collect_vars(dm_node)
            if "m" in dm_vars:
                m_expr = dm_node
                v_expr = var_node("v")
                d_expr = var_node("m")
                used_motifs = [dm.motif_hash]
                if precond_motifs:
                    pm = precond_motifs[idx % len(precond_motifs)]
                    pm_node = AlgIRNode.from_dict(pm.node_dict)
                    if "v" in _collect_vars(pm_node):
                        v_expr = op_node("lerp", op_node("square", var_node("g")), var_node("v"), const_node(0.95))
                        d_expr = pm_node
                        used_motifs.append(pm.motif_hash)
                elif grad_motifs:
                    gm = grad_motifs[idx % len(grad_motifs)]
                    d_expr = op_node("softsign", var_node("m")) if "m" not in _collect_vars(AlgIRNode.from_dict(gm.node_dict)) else AlgIRNode.from_dict(gm.node_dict)
                    used_motifs.append(gm.motif_hash)

                raw = AlgIRProgram(name=f"wscps_motif_{idx}", m_expr=m_expr, v_expr=v_expr, delta_expr=d_expr)
                cand = _safe_validate_canonicalize(raw) if self.is_enabled("type_filter") else raw
                if cand is not None:
                    ph = cand.structural_hash()
                    if ph not in seen_hashes:
                        seen_hashes.add(ph)
                        fam_match = 1.0 if target_family and target_family in dm.source_families else 0.5
                        proposals.append(
                            {
                                "proposal_id": f"wscps:motif:{target_task_fp[:8]}:{idx}",
                                "program_name": cand.name,
                                "program_hash": ph,
                                "program_dict": cand.to_dict(include_metadata=False),
                                "source": "wake_sleep_motif_composition",
                                "motif_hashes": used_motifs,
                                "similarity_score": round(fam_match * dm.utility_score, 6),
                                "type_checked": bool(self.is_enabled("type_filter")),
                            }
                        )

        # 2) Retrieve verified warm-start programs from memory_summary.
        for idx, entry in enumerate(memory_summary.get("verified_entries", ())):
            if not isinstance(entry, Mapping):
                continue
            entry_split = _normalize_split_role(entry.get("split_role", SplitRole.TRAIN.value))
            if entry_split in _FORBIDDEN_SYNTHESIS_SPLITS:
                raise DataLeakageError(f"WS-CPS refused warm-start from forbidden split {entry_split!r}")
            if entry.get("verified") is False:
                continue
            raw_prog = entry.get("program_dict")
            if raw_prog is None:
                continue
            try:
                prog = _safe_validate_canonicalize(AlgIRProgram.from_dict(raw_prog))
            except Exception as exc:
                _logger.debug("Skipping invalid warm-start candidate in WS-CPS: %s", exc)
                continue
            if prog is None:
                continue
            ph = prog.structural_hash()
            if ph in seen_hashes:
                continue
            seen_hashes.add(ph)
            efam = str(entry.get("generator_family", ""))
            sim = 1.0 if target_family and efam == target_family else 0.65
            imp = float(entry.get("improvement_score", 0.0) or 0.0)
            proposals.append(
                {
                    "proposal_id": f"wscps:mem:{target_task_fp[:8]}:{idx}",
                    "program_name": prog.name,
                    "program_hash": ph,
                    "program_dict": prog.to_dict(include_metadata=False),
                    "source": "verified_memory_replay",
                    "motif_hashes": [],
                    "similarity_score": round(sim * (0.2 + max(0.0, imp)), 6),
                    "type_checked": True,
                }
            )

        # 3) Always keep a strong compositional prior fallback if pool is sparse.
        if len(proposals) < n_out:
            for name, prog in (
                ("wscps_prior_adam", make_adam_like_program(beta1=0.9, beta2=0.999)),
                ("wscps_prior_mom", make_momentum_program(beta=0.85)),
            ):
                canon = canonicalize_program(prog).canonical_program
                ph = canon.structural_hash()
                if ph not in seen_hashes:
                    seen_hashes.add(ph)
                    proposals.append(
                        {
                            "proposal_id": f"wscps:prior:{target_task_fp[:8]}:{name}",
                            "program_name": name,
                            "program_hash": ph,
                            "program_dict": canon.to_dict(include_metadata=False),
                            "source": "compositional_prior",
                            "motif_hashes": [],
                            "similarity_score": 0.15,
                            "type_checked": True,
                        }
                    )

        proposals.sort(key=lambda p: (-p["similarity_score"], p["proposal_id"]))
        return proposals[:n_out]

    def wake_sleep_cycle(
        self,
        target_task_fp: str,
        memory_summary: Mapping[str, Any],
        trajectories: Sequence[Mapping[str, Any]] = (),
        *,
        seed: int = 0,
    ) -> dict[str, Any]:
        sleep_res = self.sleep_compress(trajectories) if trajectories else {
            "track_id": self.track_contract.track_id,
            "sleep_runs": self._sleep_runs,
            "extracted_count": len(self._motifs),
            "skipped_reason": "no_trajectories_supplied",
            "advisory_only": True,
        }
        warm = self.warm_start(target_task_fp, memory_summary)
        return {
            "track_id": self.track_contract.track_id,
            "seed": int(seed),
            "sleep_summary": sleep_res,
            "warm_start_candidates": warm,
            "motif_count": len(self._motifs),
            "ablated_components": list(self.ablated_components()),
            "advisory_only": True,
        }


# ---------------------------------------------------------------------------
# 4. PORT-004: META-SEARCH (UCB + Discounted Bandit + Rollback Gate)
# ---------------------------------------------------------------------------

DEFAULT_SEARCH_OPERATORS: tuple[str, ...] = (
    "mutate_subtree",
    "mutate_point",
    "crossover",
    "egraph_rewrite",
    "motif_inject",
)


class MetaSearchEvolutionTrack(_TrackAblationMixin):
    """Implements `MetaSearchEvolutionContract`: UCB/EXP3 operator selector with rollback guard."""

    def __init__(
        self,
        *,
        operators: Sequence[str] = DEFAULT_SEARCH_OPERATORS,
        eta: float = 0.25,
        ucb_c: float = 0.5,
        min_weight: float = 0.05,
        rollback_tolerance: float = 0.005,
        ablated_components: Sequence[str] = (),
    ) -> None:
        self._init_track("META-SEARCH", ablated_components)
        if not operators:
            raise ValueError("operators must be non-empty")
        self.operators = tuple(str(op) for op in operators)
        self.eta = require_finite_float(eta, "eta", min_value=0.0, max_value=2.0)
        self.ucb_c = require_finite_float(ucb_c, "ucb_c", min_value=0.0, max_value=5.0)
        self.min_weight = require_finite_float(min_weight, "min_weight", min_value=0.0, max_value=1.0 / len(self.operators))
        self.rollback_tolerance = require_finite_float(rollback_tolerance, "rollback_tolerance", min_value=0.0)
        u = 1.0 / float(len(self.operators))
        self._weights: dict[str, float] = {op: u for op in self.operators}
        self._safe_weights: dict[str, float] = dict(self._weights)
        self._best_val_score: float | None = None

    def current_weights(self) -> dict[str, float]:
        return dict(self._weights)

    def _normalize_with_floor(self, raw: Mapping[str, float]) -> dict[str, float]:
        n = len(self.operators)
        vals = {op: max(1e-9, float(raw.get(op, 1.0 / n))) for op in self.operators}
        tot = sum(vals.values())
        floored = {op: max(self.min_weight, vals[op] / tot) for op in self.operators}
        tot2 = sum(floored.values())
        normed = {op: round(floored[op] / tot2, 6) for op in self.operators}
        last_op = self.operators[-1]
        normed[last_op] = round(1.0 - sum(v for k, v in normed.items() if k != last_op), 6)
        return normed

    def evolve_policy(self, experience_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not self.is_enabled("experience_ledger") or not experience_records:
            u = round(1.0 / float(len(self.operators)), 6)
            uniform = {op: u for op in self.operators}
            last_op = self.operators[-1]
            uniform[last_op] = round(1.0 - sum(v for k, v in uniform.items() if k != last_op), 6)
            return {
                "track_id": self.track_contract.track_id,
                "op_weights": uniform,
                "ucb_scores": {op: 0.0 for op in self.operators},
                "selected_operator": self.operators[0],
                "rolled_back": False,
                "episodes_processed": 0,
                "policy_sha256": sha256_canonical(uniform),
                "ablated_components": list(self.ablated_components()),
                "advisory_only": True,
            }

        counts: dict[str, int] = {op: 0 for op in self.operators}
        reward_sums: dict[str, float] = {op: 0.0 for op in self.operators}
        val_scores: list[float] = []
        processed = 0

        for rec in experience_records:
            if not isinstance(rec, Mapping):
                continue
            if rec.get("rolled_back", False):
                continue
            if "validation_fitness" in rec:
                raw_vf = rec["validation_fitness"]
                if isinstance(raw_vf, bool) or not isinstance(raw_vf, (int, float)) or not math.isfinite(float(raw_vf)):
                    raise ContractValidationError(
                        f"MetaSearchEvolutionTrack rejected non-finite validation_fitness={raw_vf!r}"
                    )
                val_scores.append(float(raw_vf))
            if "op_success_rates" in rec and isinstance(rec["op_success_rates"], Mapping):
                processed += 1
                for op in self.operators:
                    if op in rec["op_success_rates"]:
                        r = float(rec["op_success_rates"][op])
                        if math.isfinite(r):
                            counts[op] += 1
                            reward_sums[op] += r
            elif "operator" in rec:
                op = str(rec["operator"])
                if op in counts:
                    r = float(rec.get("reward", rec.get("improvement_score", 0.0)))
                    if math.isfinite(r):
                        counts[op] += 1
                        reward_sums[op] += r
                        processed += 1

        total_pulls = max(1, sum(counts.values()))
        ucb_scores: dict[str, float] = {}
        means: dict[str, float] = {}
        for op in self.operators:
            if counts[op] == 0:
                means[op] = 0.0
                ucb_scores[op] = round(self.ucb_c * math.sqrt(2.0 * math.log(total_pulls + 1.0)), 6)
            else:
                mean_r = reward_sums[op] / float(counts[op])
                means[op] = mean_r
                bonus = self.ucb_c * math.sqrt(2.0 * math.log(total_pulls + 1.0) / float(counts[op]))
                ucb_scores[op] = round(mean_r + bonus, 6)

        avg_mean = sum(means.values()) / float(len(self.operators))
        raw_weights = {
            op: self._weights[op] * math.exp(max(-1.0, min(1.0, self.eta * (means[op] - avg_mean))))
            for op in self.operators
        }
        candidate_weights = self._normalize_with_floor(raw_weights)

        rolled_back = False
        if self.is_enabled("rollback_gate") and val_scores:
            latest_val = val_scores[-1]
            if self._best_val_score is not None and latest_val + self.rollback_tolerance < self._best_val_score:
                rolled_back = True
                candidate_weights = dict(self._safe_weights)
            else:
                self._best_val_score = latest_val if self._best_val_score is None else max(self._best_val_score, latest_val)
                self._safe_weights = dict(candidate_weights)
        elif not self.is_enabled("rollback_gate") or self._best_val_score is None:
            self._safe_weights = dict(candidate_weights)

        self._weights = dict(candidate_weights)
        selected_op = max(self.operators, key=lambda op: (ucb_scores[op], candidate_weights[op]))
        return {
            "track_id": self.track_contract.track_id,
            "op_weights": dict(candidate_weights),
            "ucb_scores": ucb_scores,
            "selected_operator": selected_op,
            "rolled_back": rolled_back,
            "episodes_processed": processed,
            "policy_sha256": sha256_canonical(candidate_weights),
            "ablated_components": list(self.ablated_components()),
            "advisory_only": True,
        }


# ---------------------------------------------------------------------------
# 5. PORT-005: TTA (Bounded Test-Time Adaptation)
# ---------------------------------------------------------------------------


class TestTimeAdaptationTrack(_TrackAblationMixin):
    """Implements `TestTimeAdaptationContract`: bounded TTA with strict `max_steps` & divergence guard."""

    def __init__(
        self,
        *,
        initial_lr_scale: float = 1.0,
        initial_momentum_beta: float = 0.85,
        initial_grad_clip: float = 1.5,
        ablated_components: Sequence[str] = (),
    ) -> None:
        self._init_track("TTA", ablated_components)
        self.initial_lr_scale = require_finite_float(initial_lr_scale, "initial_lr_scale", min_value=0.05, max_value=4.0)
        self.initial_momentum_beta = require_finite_float(initial_momentum_beta, "initial_momentum_beta", min_value=0.0, max_value=0.98)
        self.initial_grad_clip = require_finite_float(initial_grad_clip, "initial_grad_clip", min_value=0.1, max_value=10.0)

    def adapt(self, task_observations: Sequence[Mapping[str, Any]], *, max_steps: int) -> dict[str, Any]:
        cap_steps = require_int_not_bool(max_steps, "max_steps", min_value=0, max_value=1000)
        lr_scale = self.initial_lr_scale
        beta = self.initial_momentum_beta
        grad_clip = self.initial_grad_clip

        steps_executed = 0
        divergence_events = 0
        reverted_to_safe = False

        for obs in task_observations:
            if steps_executed >= cap_steps:
                break
            if not isinstance(obs, Mapping):
                continue
            steps_executed += 1
            loss_before = obs.get("loss_before")
            loss_after = obs.get("loss_after")
            grad_norm = obs.get("grad_norm")
            sign_flip_rate = float(obs.get("sign_flip_rate", 0.0))

            non_finite = any(
                v is not None and (isinstance(v, bool) or not math.isfinite(float(v)))
                for v in (loss_before, loss_after, grad_norm, sign_flip_rate)
            )
            diverged = non_finite
            if not non_finite and loss_before is not None and loss_after is not None:
                lb = float(loss_before)
                la = float(loss_after)
                if la > lb * 1.05 + 1e-12:
                    diverged = True

            if diverged:
                divergence_events += 1
                if self.is_enabled("divergence_guard"):
                    lr_scale *= 0.5
                    grad_clip = max(0.25, grad_clip * 0.75)
                    beta = max(0.0, beta - 0.1)
                    if divergence_events >= 2 or non_finite:
                        lr_scale = min(self.initial_lr_scale * 0.5, lr_scale)
                        beta = self.initial_momentum_beta
                        reverted_to_safe = True
            else:
                # Smooth progress: gently increase lr_scale if monotonic descent & low oscillation.
                if loss_before is not None and loss_after is not None:
                    lb = max(1e-12, float(loss_before))
                    la = float(loss_after)
                    rel_drop = (lb - la) / lb
                    if rel_drop > 0.05 and sign_flip_rate < 0.35:
                        lr_scale *= 1.08
                        beta = min(0.95, beta + 0.02)
                    elif sign_flip_rate >= 0.45:
                        beta = max(0.2, beta - 0.05)
                        lr_scale *= 0.9

            if self.is_enabled("adaptation_cap"):
                lr_scale = max(0.1, min(2.5, lr_scale))
                beta = max(0.0, min(0.95, beta))
                grad_clip = max(0.25, min(5.0, grad_clip))

        return {
            "track_id": self.track_contract.track_id,
            "steps_executed": steps_executed,
            "max_steps": cap_steps,
            "adapted_params": {
                "lr_scale": round(lr_scale, 6),
                "momentum_beta": round(beta, 6),
                "grad_clip": round(grad_clip, 6),
            },
            "divergence_events": divergence_events,
            "reverted_to_safe": reverted_to_safe,
            "ablated_components": list(self.ablated_components()),
            "advisory_only": True,
        }


# ---------------------------------------------------------------------------
# 6. ALG-002: Canonical definitions live in `amde.aim_ultra.alg_portfolio`
# (Re-exported above for backward compatibility with zero duplicate authority.)
# ---------------------------------------------------------------------------
