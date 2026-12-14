"""AMDE 7.0 Stability-Regularized Multi-Task Behavioral-UCB Discovery Engine.

Strict scientific fairness invariants:
- Zero-prior search: NEVER seeds Adam/Lion/RMSProp into initial populations.
- Strict separation between `eval_budget` (matched full-evaluation count, ASHA off)
  and `compute_budget` (matched wall-clock seconds, Rust Rayon batch execution).
- Zero test leakage: `SealedOODSuite` is NEVER accessed during discovery or validation
  selection; if provided, it is opened strictly once at the end for final evaluation.
- Exact raw V6 fitness is always recorded alongside V7's stability-regularized score so
  all comparisons against V6 and classical baselines use the identical evaluation metric.

V7.2 Evidence-Driven Upgrades (from Round 1 forensic profiling & 10-seed diagnostics):
1. Fused Rust Rayon candidate screening (`native_screen_candidates_batch`) + JSON batch
   evaluation (`native_eval_programs_json_batch`) eliminates 86.6% Python AST/compile
   overhead identified by cProfile.
2. Short-horizon ASHA disabled by default (`use_asha_screening=False`) after Round 1
   showed ASHA hurt both throughput (45 vs 120 evals/s) and Sealed OOD (0.665 vs 0.815).
3. Farthest-point behavioral diversity initialization over 48 screened zero-prior random
   proposals ensures broad initial niche coverage without wasting task evaluations.
4. Multi-task per-family Ridge+kNN UCB surrogate over 18-D behavioral features (including
   100x scale stability, 25-step horizon stability, and anisotropic equalization) with
   unoccupied-niche novelty and bottleneck-task deficit bonuses.
5. Stagnation-adaptive mixed proposal pools (25% -> 50% fresh random proposals) prevent
   local-basin trapping observed on seeds 37 and 149 in Round 1.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np

from amde.v6.benchmarks import OptimizationTask, SealedOODSuite
from amde.v6.ir import (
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
from amde.v6.meta_policy import OPERATOR_NAMES, OnlineOperatorBandit, SearchPolicyGenome
from amde.v6.operators import (
    crossover,
    motif_inject,
    mutate_point,
    mutate_subtree,
    random_expr,
    random_program,
)
from amde.v6.qd_archive import BehavioralMAPElites, BehavioralProbe, MotifLibrary, MotifRecord, _iter_subtrees

from .adaptive_selection import CostAwareVoISelector
from .adversarial import AdversarialCoEvolutionManager
from .behavioral_fingerprint import BehavioralFingerprintIndex
from .compositional import CompositionalSynthesizer, TypedMotifLibrary
from .meta_strategy import TraceableMetaSearchPolicy
from .native import (
    NATIVE_AVAILABLE,
    native_behavioral_probe,
    native_egraph_canonicalize,
    native_eval_batch,
    native_eval_programs_json_batch,
    native_eval_task_suite,
    native_screen_candidates_batch,
)

_OP_FAMILY_INDEX: dict[str, int] = {
    "add": 0,
    "sub": 0,
    "neg": 0,
    "mul": 1,
    "square": 1,
    "div": 2,
    "div_pos": 2,
    "safe_div": 2,
    "rsqrt_safe": 3,
    "sqrt_abs": 3,
    "exp_neg": 3,
    "log1p_abs": 3,
    "sign": 4,
    "tanh": 4,
    "softsign": 4,
    "clip_unit": 4,
    "clip_sym": 4,
    "abs": 5,
    "max": 5,
    "min": 5,
    "rms_norm": 5,
    "mean_abs": 5,
    "max_abs": 5,
    "mean_dot": 5,
    "lerp": 6,
}


@dataclass(frozen=True)
class V7DiscoveryConfig:
    """Explicit, serializable configuration for an AMDE V7 discovery run."""

    protocol: str = "eval_budget"  # "eval_budget" | "compute_budget"
    eval_budget: int = 60
    time_budget_s: Optional[float] = None
    seed: int = 42
    pool_size: int = 24
    init_screen_pool: int = 48
    surrogate_warmup: int = 10
    ucb_beta: float = 0.35
    novelty_gamma: float = 0.06
    deficit_gamma: float = 0.12
    batch_size: int = 8
    workers: int = 4
    use_asha_screening: bool = False  # Falsified in Round 1; retained as opt-in ablation
    asha_rung1_steps: int = 25
    validation_top_k: int = 3
    use_scale_invariance_probe: bool = True
    use_stability_regularization: bool = True
    use_surrogate_pool: bool = True
    use_diverse_init: bool = True
    use_coupled_state_mutation: bool = True
    use_memetic_polish: bool = True
    use_constant_polish: bool = True
    complexity_penalty: Optional[float] = None
    use_simd: bool = True
    lr_grid: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1)
    # Phase 4 Omega Research Tracks (opt-in individually; see `omega_default()`)
    use_voi_selection: bool = False
    use_semantic_fingerprint_index: bool = False
    use_adversarial_coevolution: bool = False
    use_compositional_synthesis: bool = False
    meta_policy_history_path: Optional[str] = None
    adversarial_blend_weight: float = 0.15

    @classmethod
    def omega_default(cls, **overrides: Any) -> "V7DiscoveryConfig":
        """Configuration preset activating validation-proven V7 Omega tracks (7.1, 7.3, 7.4).

        Track 7.2 (approximate LSH deduplication) remains available via
        `use_semantic_fingerprint_index=True`, but validation ablation showed exact
        EGraph + exact 3-trajectory probe dedup (0.5898 -> 0.6192 with 7.1 VoI)
        outperformed approximate cosine pruning (0.5828) on tight 40-eval budgets.
        """
        params: dict[str, Any] = {
            "use_voi_selection": True,
            "use_semantic_fingerprint_index": False,
            "use_adversarial_coevolution": True,
            "use_compositional_synthesis": True,
        }
        params.update(overrides)
        return cls(**params)

    def __post_init__(self) -> None:
        if self.protocol not in ("eval_budget", "compute_budget"):
            raise ValueError(f"Unsupported protocol {self.protocol!r}; expected 'eval_budget' or 'compute_budget'")
        if self.protocol == "compute_budget":
            if self.time_budget_s is None or float(self.time_budget_s) <= 0.0:
                raise ValueError("compute_budget protocol requires positive time_budget_s")
        if self.eval_budget < 1:
            raise ValueError("eval_budget must be >= 1")
        if self.pool_size < 1:
            raise ValueError("pool_size must be >= 1")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")

    @property
    def effective_complexity_penalty(self) -> float:
        """MDL/BIC complexity regularization scaled to hypothesis-search regime.

        Low-budget symbolic search (`eval_budget`) uses mild regularization (0.002)
        so 2-register coupled-state structures are not prematurely suppressed;
        high-throughput search (`compute_budget`, ~600 hypotheses) applies stronger
        Occam parsimony (0.025) to prevent bloat overfitting across Validation -> OOD.
        """
        if self.complexity_penalty is not None:
            return float(self.complexity_penalty)
        return 0.025 if self.protocol == "compute_budget" else 0.002

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_stability_score(
    eval_res: dict[str, Any],
    total_nodes: int,
    *,
    complexity_penalty: float = 0.002,
) -> dict[str, float]:
    """Compute stability-regularized selection objective at zero extra evaluation cost."""
    raw_fitness = max(0.0, float(eval_res.get("fitness", 0.0)))
    if eval_res.get("diverged_all", False) or raw_fitness <= 0.0:
        return {
            "raw_fitness": 0.0,
            "worst_quartile": 0.0,
            "lr_robustness": 0.0,
            "complexity_norm": min(1.0, max(0.0, (total_nodes - 3) / 45.0)),
            "stability_score": 0.0,
        }

    per_task = eval_res.get("per_task", {})
    task_scores = sorted(float(v.get("score", 0.0)) for v in per_task.values())
    if task_scores:
        q_cnt = max(1, len(task_scores) // 4)
        worst_quartile = sum(task_scores[:q_cnt]) / q_cnt
    else:
        worst_quartile = raw_fitness

    lr_entries = eval_res.get("per_lr_scores", [])
    lr_scores = [max(0.0, float(s)) for _, s in lr_entries] if lr_entries else []
    if len(lr_scores) >= 2:
        best_idx = max(range(len(lr_scores)), key=lambda i: lr_scores[i])
        best_val = max(1e-6, lr_scores[best_idx])
        neighbors = []
        if best_idx > 0:
            neighbors.append(lr_scores[best_idx - 1])
        if best_idx + 1 < len(lr_scores):
            neighbors.append(lr_scores[best_idx + 1])
        adj_mean = sum(neighbors) / max(1, len(neighbors))
        lr_robustness = max(0.0, min(1.0, adj_mean / best_val))
    else:
        lr_robustness = 1.0

    complexity_norm = min(1.0, max(0.0, (total_nodes - 3) / 45.0))
    stability_score = (
        0.65 * raw_fitness
        + 0.20 * worst_quartile
        + 0.15 * (raw_fitness * lr_robustness)
        - float(complexity_penalty) * complexity_norm
    )
    return {
        "raw_fitness": round(raw_fitness, 6),
        "worst_quartile": round(worst_quartile, 6),
        "lr_robustness": round(lr_robustness, 6),
        "complexity_norm": round(complexity_norm, 6),
        "stability_score": round(max(0.0, stability_score), 6),
    }


def _count_op_families(node: IRNode, counts: list[float]) -> None:
    stack = [node]
    while stack:
        cur = stack.pop()
        op = str(getattr(cur, "op", ""))
        idx = _OP_FAMILY_INDEX.get(op, 7)
        counts[idx] += 1.0
        stack.extend(cur.args)


def extract_behavioral_features(program: AlgIRProgram, probe_result: dict[str, Any]) -> np.ndarray:
    """Deterministic 18-D behavioral + structural feature vector matching Rust crate."""
    desc = probe_result.get("descriptor", [0.0, 0.0, 0.0, 0.0])
    scale_stab = float(probe_result.get("scale_stability", 1.0))
    horizon_stab = float(probe_result.get("horizon_stability", 1.0))
    aniso_eq = float(probe_result.get("aniso_equalization", 0.5))
    m_nodes = program.m_expr.node_count()
    v_nodes = program.v_expr.node_count()
    d_nodes = program.delta_expr.node_count()
    total = max(1, m_nodes + v_nodes + d_nodes)

    op_counts = [0.0] * 8
    _count_op_families(program.m_expr, op_counts)
    _count_op_families(program.v_expr, op_counts)
    _count_op_families(program.delta_expr, op_counts)
    op_freqs = [c / float(total) for c in op_counts]

    vec = [
        float(desc[0]),
        float(desc[1]),
        float(desc[2]),
        float(desc[3]),
        scale_stab,
        horizon_stab,
        aniso_eq,
        min(1.0, m_nodes / 20.0),
        min(1.0, v_nodes / 20.0),
        min(1.0, d_nodes / 20.0),
        *op_freqs,
    ]
    return np.asarray(vec, dtype=np.float64)


class MultiTaskBehavioralUCBSurrogate:
    """Multi-output Ridge regression over per-task scores + LR robustness + k-NN UCB."""

    def __init__(
        self,
        n_tasks: int,
        *,
        alpha: float = 1.5,
        beta: float = 0.35,
        k_neighbors: int = 5,
    ) -> None:
        self.n_tasks = max(1, int(n_tasks))
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.k_neighbors = int(k_neighbors)
        self._xs: list[np.ndarray] = []
        # Target columns: [t_0, ..., t_{T-1}, lr_robustness, stability_score]
        self._ys: list[np.ndarray] = []
        self._best_per_task = np.zeros(self.n_tasks, dtype=np.float64)
        self._dirty = True
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._x_norm: Optional[np.ndarray] = None
        self._w_mat: Optional[np.ndarray] = None
        self._y_mean: Optional[np.ndarray] = None
        self._resid_scale: float = 0.1

    @property
    def n_samples(self) -> int:
        return len(self._ys)

    def add_observation(
        self,
        features: np.ndarray,
        task_scores: Sequence[float],
        lr_robustness: float,
        stability_score: float,
    ) -> None:
        ts = np.asarray(task_scores, dtype=np.float64)
        if ts.size != self.n_tasks:
            ts = np.full(self.n_tasks, float(stability_score), dtype=np.float64)
        self._best_per_task = np.maximum(self._best_per_task, ts)
        y_row = np.concatenate([ts, [float(lr_robustness), float(stability_score)]])
        self._xs.append(np.asarray(features, dtype=np.float64))
        self._ys.append(y_row)
        self._dirty = True

    def _fit(self) -> None:
        x_mat = np.vstack(self._xs)
        y_mat = np.vstack(self._ys)
        mean = np.mean(x_mat, axis=0)
        std = np.std(x_mat, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x_norm = (x_mat - mean) / std
        y_mean = np.mean(y_mat, axis=0)
        y_cent = y_mat - y_mean[None, :]
        dim = x_norm.shape[1]
        gram = x_norm.T @ x_norm + self.alpha * np.eye(dim, dtype=np.float64)
        rhs = x_norm.T @ y_cent
        try:
            w_mat = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            w_mat = np.zeros((dim, y_mat.shape[1]), dtype=np.float64)
        preds = x_norm @ w_mat + y_mean[None, :]
        resid = float(np.std(y_mat[:, -1] - preds[:, -1]))
        self._mean = mean
        self._std = std
        self._x_norm = x_norm
        self._w_mat = w_mat
        self._y_mean = y_mean
        self._resid_scale = max(0.03, min(0.45, resid))
        self._dirty = False

    def score_candidate(
        self,
        features: np.ndarray,
        *,
        is_empty_niche: bool = False,
        novelty_gamma: float = 0.06,
        deficit_gamma: float = 0.12,
        complexity_norm: float = 0.0,
    ) -> tuple[float, float, float]:
        """Returns (acquisition_score, predicted_stability, uncertainty)."""
        if len(self._ys) < 4:
            # Cold-start: favor sound scale/horizon stability + niche exploration
            sound = 0.25 * (float(features[4]) + float(features[5]) + float(features[6]))
            nov = novelty_gamma if is_empty_niche else 0.0
            return (sound + nov, sound, 0.2)

        if self._dirty:
            self._fit()
        assert self._mean is not None and self._std is not None
        assert self._x_norm is not None and self._w_mat is not None and self._y_mean is not None

        z = (np.asarray(features, dtype=np.float64) - self._mean) / self._std
        pred_vec = z @ self._w_mat + self._y_mean
        pred_tasks = np.clip(pred_vec[: self.n_tasks], 0.0, 1.0)
        pred_lr_rob = float(np.clip(pred_vec[self.n_tasks], 0.0, 1.0))
        pred_direct = float(np.clip(pred_vec[self.n_tasks + 1], 0.0, 1.1))

        # Reconstruct structured stability prediction from predicted task vector
        sorted_t = np.sort(pred_tasks)
        q_cnt = max(1, self.n_tasks // 4)
        pred_mean = float(np.mean(sorted_t))
        pred_cvar = float(np.mean(sorted_t[:q_cnt]))
        pred_struct = (
            0.65 * pred_mean
            + 0.20 * pred_cvar
            + 0.15 * (pred_mean * pred_lr_rob)
            - 0.002 * complexity_norm
        )
        pred_stab = 0.5 * pred_struct + 0.5 * pred_direct

        # Standardized k-NN exploration uncertainty
        dists = np.linalg.norm(self._x_norm - z[None, :], axis=1)
        k = min(self.k_neighbors, len(dists))
        nearest = np.partition(dists, k - 1)[:k] if k < len(dists) else dists
        dist_norm = float(np.mean(nearest)) / math.sqrt(float(z.size))
        uncert = self._resid_scale * min(2.0, dist_norm)

        # Bottleneck task-deficit information gain
        worst_idx = int(np.argmin(self._best_per_task))
        deficit_gain = max(0.0, float(pred_tasks[worst_idx]) - float(self._best_per_task[worst_idx]))
        nov_bonus = novelty_gamma if is_empty_niche else 0.0

        acq = pred_stab + self.beta * uncert + nov_bonus + deficit_gamma * deficit_gain
        return (acq, pred_stab, uncert)


# Backward-compatible alias
BehavioralUCBSurrogate = MultiTaskBehavioralUCBSurrogate


def _farthest_point_select(
    survivors: Sequence[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Select k diverse behavioral survivors via max-min farthest-point sampling."""
    if len(survivors) <= k:
        return list(survivors)
    pts = np.asarray([s["features"][:7] for s in survivors], dtype=np.float64)
    # Start at highest universal mathematical soundness (scale + horizon + aniso_eq)
    soundness = pts[:, 4] + pts[:, 5] + pts[:, 6]
    chosen_idx = [int(np.argmax(soundness))]
    min_dists = np.linalg.norm(pts - pts[chosen_idx[0]][None, :], axis=1)
    min_dists[chosen_idx[0]] = -1.0
    while len(chosen_idx) < k:
        # Tie-break mildly by soundness so we don't pick degenerate corners
        score = min_dists + 0.15 * soundness
        score[chosen_idx] = -1e9
        nxt = int(np.argmax(score))
        chosen_idx.append(nxt)
        d_new = np.linalg.norm(pts - pts[nxt][None, :], axis=1)
        min_dists = np.minimum(min_dists, d_new)
        min_dists[chosen_idx] = -1.0
    return [survivors[i] for i in chosen_idx]


def _fast_sleep_extract(
    motif_lib: MotifLibrary,
    archive_entries: list[Any],
    *,
    top_k: int = 24,
    min_distinct_niches: int = 2,
) -> int:
    """Fast Wake-Sleep motif extraction over ALREADY Rust-canonicalized archive elites.

    Eliminates 840+ redundant Python `egraph.canonicalize_ir_node` calls discovered by cProfile
    (34.6% of compute-budget runtime) because every archive entry was already saturated in Rust.
    """
    motif_lib.extractions_run += 1
    if len(archive_entries) < 2:
        return 0
    ranked = sorted(archive_entries, key=lambda e: e.fitness, reverse=True)[:top_k]
    buckets: dict[str, dict[str, Any]] = {}
    for entry in ranked:
        for expr in (entry.program.m_expr, entry.program.v_expr, entry.program.delta_expr):
            for sub in _iter_subtrees(expr, min_nodes=3, max_nodes=10):
                c_json = sub.canonical_json()
                slot = buckets.get(c_json)
                if slot is None:
                    slot = {"node": sub, "niches": set(), "fitnesses": [], "sources": set()}
                    buckets[c_json] = slot
                slot["niches"].add(entry.niche)
                slot["fitnesses"].append(entry.fitness)
                slot["sources"].add(entry.egraph_hash)

    candidates: list[MotifRecord] = []
    for c_json, slot in buckets.items():
        niches = slot["niches"]
        sources = slot["sources"]
        fitnesses = slot["fitnesses"]
        if len(niches) < min_distinct_niches and len(sources) < 2:
            continue
        mean_fit = sum(fitnesses) / max(1, len(fitnesses))
        score = (len(niches) + 0.5 * len(sources)) * max(0.01, mean_fit)
        candidates.append(
            MotifRecord(
                motif_hash=c_json[:16],
                node=slot["node"],
                niche_count=len(niches),
                mean_fitness=mean_fit,
                score=score,
                source_hashes=tuple(sorted(sources)[:4]),
            )
        )
    candidates.sort(key=lambda m: (m.score, m.mean_fitness), reverse=True)
    motif_lib.motifs = candidates[: motif_lib.max_motifs]
    return len(motif_lib.motifs)


def _mutate_coupled_state(parent: AlgIRProgram, rng: random.Random) -> AlgIRProgram:
    """Zero-prior co-evolutionary operator: simultaneously updates a state register (m or v)
    and couples that register into delta_expr in ONE step.

    Solves the 2-step dead-register evolutionary valley where mutating an unused state
    register alone produces a behavioral duplicate, while wiring an uninitialized register
    into delta_expr alone fails immediately. Uses general AlgIR primitives only.
    """
    state_name = rng.choice(["m", "v"])
    s_var = var_node(state_name)
    # General first-order recurrence on the chosen state register: lerp(u, s, c)
    # where u is a general typed expression (e.g. unary/binary transform of existing vars)
    ema_c = const_node(round(rng.uniform(0.5, 0.995), 4))
    u_expr = random_expr(rng, target_type=IRType.VEC, max_depth=rng.randint(2, 3))
    new_state_expr = make_op_node("lerp", [u_expr, s_var, ema_c])

    # General consumer transform of the updated state register coupled into delta_expr
    unary_op = rng.choice(["rsqrt_safe", "sqrt_abs", "abs", "tanh", "softsign", "sign", "clip_unit", "identity"])
    s_feat = s_var if unary_op == "identity" else make_op_node(unary_op, [s_var])
    comb_op = rng.choice(["mul", "div_pos", "lerp", "add", "sub", "clip_sym"])
    base_d = parent.delta_expr
    # Keep AST compact within MAX_NODES_PER_EXPR=32
    if base_d.node_count() > 22:
        base_d = random_expr(rng, target_type=IRType.VEC, max_depth=2)
    try:
        if comb_op == "lerp":
            w_c = const_node(round(rng.uniform(0.05, 0.95), 4))
            new_d = make_op_node("lerp", [base_d, s_feat, w_c])
        elif comb_op == "clip_sym":
            c_lim = const_node(round(rng.uniform(0.5, 6.0), 4))
            new_d = make_op_node("clip_sym", [make_op_node("mul", [base_d, s_feat]), c_lim])
        else:
            new_d = make_op_node(comb_op, [base_d, s_feat])

        m_e = new_state_expr if state_name == "m" else parent.m_expr
        v_e = new_state_expr if state_name == "v" else parent.v_expr
        return AlgIRProgram(m_expr=m_e, v_expr=v_e, delta_expr=new_d, name=f"{parent.name}_cp")
    except IRValidationError:
        return mutate_subtree(parent, rng)


def _propose_constant_perturbations(
    program: AlgIRProgram,
    rng: random.Random,
    n_variants: int = 8,
) -> list[AlgIRProgram]:
    """Generate continuous multi-constant perturbations around an elite program's scalar leaves."""
    consts = program_extract_constants(program)
    if not consts:
        return []
    variants: list[AlgIRProgram] = []
    for k in range(n_variants):
        new_c = list(consts)
        # Alternate single-coordinate refinement and joint vector perturbation
        indices = [rng.randrange(len(new_c))] if (k % 2 == 0 and len(new_c) > 1) else list(range(len(new_c)))
        for idx in indices:
            val = float(new_c[idx])
            if 0.0 < val < 1.0:
                # Logit-space perturbation smoothly explores [0.01, 0.999] EMA/blend regimes
                p = min(0.9995, max(0.0005, val))
                logit = math.log(p / (1.0 - p)) + rng.gauss(0.0, 0.85)
                nv = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, logit))))
            elif abs(val) < 1e-6:
                nv = rng.choice([0.01, 0.1, 0.5, 0.9, 0.99]) * (1.0 if rng.random() < 0.8 else -1.0)
            else:
                # Multiplicative + additive step; occasionally jump into (0.5, 0.99) if out of range
                if rng.random() < 0.25:
                    nv = rng.uniform(0.5, 0.995)
                else:
                    nv = val * math.exp(rng.gauss(0.0, 0.35)) + rng.gauss(0.0, 0.05)
            new_c[idx] = round(max(-1e4, min(1e4, nv)), 5)
        try:
            cand = program_with_constants(program, new_c)
            variants.append(cand)
        except IRValidationError:
            continue
    return variants


def _select_pareto_diverse_top_k(
    archive: BehavioralMAPElites,
    fallback_prog: AlgIRProgram,
    k: int = 5,
) -> list[AlgIRProgram]:
    """Select Pareto-diverse archive elites: overall best, best compact (Occam <= 18 nodes),
    and highest-scoring elites from distinct behavioral niches (prevents 3 bloated clones)."""
    entries = sorted(archive.entries(), key=lambda e: e.fitness, reverse=True)
    if not entries:
        return [fallback_prog]

    chosen: list[AlgIRProgram] = []
    seen_hashes: set[str] = set()
    seen_niches: set[tuple[int, int, int, int]] = set()

    def _add(entry: Any) -> None:
        h = entry.egraph_hash
        if h not in seen_hashes:
            seen_hashes.add(h)
            seen_niches.add(entry.niche)
            chosen.append(entry.program)

    # 1. Overall top stability-regularized elite
    _add(entries[0])

    # 2. Best compact elite (Occam's Razor Pareto knee: <= 18 total nodes)
    compact = [e for e in entries if e.program.total_nodes() <= 18 and e.egraph_hash not in seen_hashes]
    if compact:
        _add(compact[0])

    # 3. Remaining slots prioritize distinct behavioral niches before same-niche runners-up
    for e in entries:
        if len(chosen) >= k:
            break
        if e.niche not in seen_niches:
            _add(e)
    for e in entries:
        if len(chosen) >= k:
            break
        _add(e)
    return chosen


def _extract_task_vector(eval_res: dict[str, Any], task_ids: Sequence[str]) -> list[float]:
    per_task = eval_res.get("per_task", {})
    return [float(per_task.get(tid, {}).get("score", 0.0)) for tid in task_ids]


class AMDEV7DiscoveryEngine:
    """AMDE 7.0 autonomous optimizer discovery engine built on fused Rust Rayon execution."""

    def __init__(
        self,
        config: Optional[V7DiscoveryConfig] = None,
        *,
        policy: Optional[SearchPolicyGenome] = None,
    ) -> None:
        self.config = config if config is not None else V7DiscoveryConfig()
        self.policy = policy if policy is not None else SearchPolicyGenome.default()

    def _generate_raw_batch(
        self,
        n_proposals: int,
        rng: random.Random,
        archive: BehavioralMAPElites,
        bandit: OnlineOperatorBandit,
        motif_lib: MotifLibrary,
        counters: dict[str, int],
        *,
        random_frac: float,
        generation: int,
        typed_motif_lib: Optional[TypedMotifLibrary] = None,
        comp_synth: Optional[CompositionalSynthesizer] = None,
    ) -> list[tuple[AlgIRProgram, str, tuple[str, ...], Optional[str]]]:
        """Generate cheap raw candidate ASTs without invoking Python EGraph or bytecode compile."""
        out: list[tuple[AlgIRProgram, str, tuple[str, ...], Optional[str]]] = []
        has_parents = bool(archive.niches)
        comp_queue: list[AlgIRProgram] = []
        if has_parents and typed_motif_lib is not None and comp_synth is not None and typed_motif_lib.total_motifs() >= 2:
            top_elites = [e.program for e in archive.top_k(6)]
            comp_queue = comp_synth.synthesize_batch(top_elites, typed_motif_lib, rng, n_proposals=max(1, n_proposals // 5))
        for j in range(n_proposals):
            counters["proposals"] += 1
            if (not has_parents) or (rng.random() < random_frac):
                cand = random_program(rng, name=f"v7_r_{generation}_{j}")
                op_name = "init_random" if not has_parents else "random_explore"
                counters["random_proposals"] += 1
                out.append((cand, op_name, (), None))
                continue

            parent_entry = archive.sample_parent(
                rng,
                curiosity_weight=self.policy.curiosity_weight,
                fitness_weight=self.policy.fitness_weight,
                uniform_weight=self.policy.uniform_weight,
            )
            if parent_entry is None:
                cand = random_program(rng, name=f"v7_r_{generation}_{j}")
                counters["random_proposals"] += 1
                out.append((cand, "random_explore", (), None))
                continue

            if comp_queue and rng.random() < 0.25:
                cand = comp_queue.pop(0)
                counters["compositional_proposals"] = counters.get("compositional_proposals", 0) + 1
                out.append((cand, "typed_composition", (parent_entry.egraph_hash,), parent_entry.egraph_hash))
                continue

            allow_m = bool(motif_lib.motifs)
            if self.config.use_coupled_state_mutation and rng.random() < 0.28:
                cand = _mutate_coupled_state(parent_entry.program, rng)
                op_name = "coupled_state"
                p_hashes = (parent_entry.egraph_hash,)
                parent_eh = parent_entry.egraph_hash
                counters["mutation_count"] += 1
                out.append((cand, op_name, p_hashes, parent_eh))
                continue

            op_name = bandit.select(rng, allow_motif=allow_m)
            p1 = parent_entry.program
            p_hashes: tuple[str, ...] = (parent_entry.egraph_hash,)
            parent_eh: Optional[str] = parent_entry.egraph_hash
            if op_name == "mutate_subtree":
                cand = mutate_subtree(p1, rng)
                counters["mutation_count"] += 1
            elif op_name == "mutate_point":
                cand = mutate_point(p1, rng)
                counters["mutation_count"] += 1
            elif op_name == "crossover":
                p2_entry = archive.sample_parent(
                    rng,
                    curiosity_weight=self.policy.curiosity_weight,
                    fitness_weight=self.policy.fitness_weight,
                    uniform_weight=self.policy.uniform_weight,
                )
                p2 = p2_entry.program if p2_entry is not None else random_program(rng)
                cand = crossover(p1, p2, rng)
                counters["crossover_count"] += 1
                if p2_entry is not None:
                    p_hashes = (parent_entry.egraph_hash, p2_entry.egraph_hash)
            elif op_name == "egraph_rewrite":
                # Avoid slow Python egraph_rewrite_mutate; double-point/subtree perturbation
                # is immediately algebraic-canonicalized in Rust during batch screening!
                cand = mutate_point(mutate_subtree(p1, rng), rng)
                counters["mutation_count"] += 1
            elif op_name == "motif_inject":
                cand = motif_inject(p1, motif_lib, rng)
                counters["mutation_count"] += 1
            else:
                cand = mutate_subtree(p1, rng)
                counters["mutation_count"] += 1
            out.append((cand, op_name, p_hashes, parent_eh))
        return out

    def _select_validation_winner(
        self,
        archive: BehavioralMAPElites,
        best_program: AlgIRProgram,
        validation_tasks: Sequence[OptimizationTask],
        *,
        adv_mgr: Optional[AdversarialCoEvolutionManager] = None,
        adversarial_blend_weight: float = 0.15,
    ) -> dict[str, Any]:
        cands = _select_pareto_diverse_top_k(archive, best_program, k=max(1, self.config.validation_top_k))

        val_results = native_eval_batch(
            cands,
            validation_tasks,
            lr_grid=self.config.lr_grid,
            workers=self.config.workers,
            use_simd=self.config.use_simd,
        )
        adv_scores: list[float] = []
        if adv_mgr is not None and len(cands) > 1:
            adv_scores = adv_mgr.score_candidates(
                [json.dumps(p.to_dict(), separators=(",", ":")) for p in cands],
                workers=self.config.workers,
            )

        best_idx = 0
        best_key = (-1.0, -1.0)
        scored_records: list[dict[str, Any]] = []
        for idx, (prog, vres) in enumerate(zip(cands, val_results)):
            stab = compute_stability_score(
                vres, prog.total_nodes(), complexity_penalty=self.config.effective_complexity_penalty
            )
            primary = stab["stability_score"] if self.config.use_stability_regularization else stab["raw_fitness"]
            adv_s = adv_scores[idx] if idx < len(adv_scores) else primary
            blend = (
                (1.0 - float(adversarial_blend_weight)) * primary + float(adversarial_blend_weight) * adv_s
                if adv_mgr is not None and adv_scores
                else primary
            )
            key = (blend, stab["raw_fitness"])
            scored_records.append(
                {
                    "rank_candidate": idx,
                    "program_name": prog.name,
                    "nodes": prog.total_nodes(),
                    "validation_raw_fitness": stab["raw_fitness"],
                    "validation_stability_score": stab["stability_score"],
                    "adversarial_cvar_score": round(float(adv_s), 6) if adv_scores else None,
                    "selection_blended_score": round(float(blend), 6),
                    "validation_best_lr": float(vres["best_lr"]),
                    "lr_robustness": stab["lr_robustness"],
                    "worst_quartile": stab["worst_quartile"],
                }
            )
            if key > best_key:
                best_key = key
                best_idx = idx

        return {
            "selected_program": cands[best_idx],
            "selected_validation_eval": val_results[best_idx],
            "candidates_evaluated": len(cands),
            "validation_candidates": scored_records,
        }

    def discover(
        self,
        tasks: Sequence[OptimizationTask],
        *,
        validation_tasks: Optional[Sequence[OptimizationTask]] = None,
        ood_suite: Optional[SealedOODSuite] = None,
    ) -> dict[str, Any]:
        """Run autonomous discovery strictly on `tasks`, optionally selecting on `validation_tasks`
        and performing a single final sealed evaluation on `ood_suite`."""
        cfg = self.config
        if ood_suite is not None and ood_suite.is_opened:
            raise RuntimeError("SealedOODSuite was already opened before discovery; leakage violation.")

        t0 = time.monotonic()
        from pathlib import Path

        rng = random.Random(cfg.seed)
        task_ids = [str(t.task_id) for t in tasks]
        probe = BehavioralProbe(dim=8)
        archive = BehavioralMAPElites(shape=(4, 4, 3, 3))
        motif_lib = MotifLibrary(max_motifs=24)

        meta_policy_mgr: Optional[TraceableMetaSearchPolicy] = None
        meta_info: dict[str, Any] = {"source": "static_policy", "episodes_used": 0}
        active_policy = self.policy
        if cfg.meta_policy_history_path:
            meta_policy_mgr = TraceableMetaSearchPolicy(Path(cfg.meta_policy_history_path))
            active_policy, meta_info = meta_policy_mgr.recommend_policy(base=self.policy)

        bandit = OnlineOperatorBandit(active_policy.op_weights, eta=active_policy.bandit_eta)
        surrogate = MultiTaskBehavioralUCBSurrogate(
            len(task_ids),
            alpha=1.5,
            beta=cfg.ucb_beta,
            k_neighbors=5,
        )

        voi_selector = (
            CostAwareVoISelector(
                novelty_gamma=cfg.novelty_gamma,
                deficit_gamma=cfg.deficit_gamma,
            )
            if cfg.use_voi_selection
            else None
        )
        fp_index = BehavioralFingerprintIndex() if cfg.use_semantic_fingerprint_index else None
        adv_mgr: Optional[AdversarialCoEvolutionManager] = None
        if cfg.use_adversarial_coevolution:
            AdversarialCoEvolutionManager.assert_isolated_from_holdouts(task_ids)
            adv_mgr = AdversarialCoEvolutionManager(seed=cfg.seed, lr_grid=cfg.lr_grid)
            AdversarialCoEvolutionManager.assert_isolated_from_holdouts([p.task_id for p in adv_mgr.proxies])
            if validation_tasks is not None:
                val_ids = {str(t.task_id) for t in validation_tasks}
                assert not (val_ids & {p.task_id for p in adv_mgr.proxies}), "Adversarial tasks overlap validation_tasks"
        typed_motif_lib = TypedMotifLibrary() if cfg.use_compositional_synthesis else None
        comp_synth = CompositionalSynthesizer() if cfg.use_compositional_synthesis else None

        op_attempts: dict[str, int] = {op: 0 for op in OPERATOR_NAMES}
        op_successes: dict[str, int] = {op: 0 for op in OPERATOR_NAMES}

        seen_egraph_hashes: set[str] = set()
        seen_behavioral_hashes: set[str] = set()
        counters: dict[str, int] = {
            "proposals": 0,
            "algebraic_dups": 0,
            "behavioral_dups": 0,
            "semantic_fingerprint_dups": 0,
            "probe_failures": 0,
            "scale_probe_rejections": 0,
            "random_proposals": 0,
            "mutation_count": 0,
            "crossover_count": 0,
            "compositional_proposals": 0,
            "surrogate_screened": 0,
            "asha_rung1_evals": 0,
            "asha_promoted": 0,
        }

        evals_consumed = 0
        generation = 0
        last_sleep_eval = 0
        stagnation_steps = 0
        best_program: Optional[AlgIRProgram] = None
        best_eval: Optional[dict[str, Any]] = None
        best_objective = -1.0
        best_raw_fitness = -1.0
        trajectory: list[dict[str, Any]] = []

        def _budget_remaining() -> bool:
            if evals_consumed >= cfg.eval_budget:
                return False
            if cfg.time_budget_s is not None and evals_consumed > 0 and (time.monotonic() - t0) >= cfg.time_budget_s:
                return False
            return True

        def _materialize_program(surv: dict[str, Any]) -> AlgIRProgram:
            cached = surv.get("_program")
            if isinstance(cached, AlgIRProgram):
                return cached
            prog = AlgIRProgram.from_dict(json.loads(surv["canonical_json"]))
            surv["_program"] = prog
            return prog

        def _record_eval(
            surv: dict[str, Any],
            res: dict[str, Any],
            op_name: str,
            parent_hashes: tuple[str, ...],
        ) -> tuple[bool, bool, AlgIRProgram]:
            nonlocal best_program, best_eval, best_objective, best_raw_fitness, stagnation_steps
            prog = _materialize_program(surv)
            stab = compute_stability_score(
                res, int(surv["total_nodes"]), complexity_penalty=cfg.effective_complexity_penalty
            )
            obj_score = stab["stability_score"] if cfg.use_stability_regularization else stab["raw_fitness"]
            raw_fit = stab["raw_fitness"]
            feats = np.asarray(surv["features"], dtype=np.float64)
            surrogate.add_observation(
                feats,
                _extract_task_vector(res, task_ids),
                stab["lr_robustness"],
                obj_score,
            )

            desc_tuple = tuple(float(v) for v in surv["descriptor"])
            assert len(desc_tuple) == 4
            inserted, _ = archive.add(
                prog,
                egraph_hash=str(surv["egraph_hash"]),
                behavioral_hash=str(surv["behavioral_hash"]),
                fitness=obj_score,
                descriptor=(desc_tuple[0], desc_tuple[1], desc_tuple[2], desc_tuple[3]),
                generation=generation,
                operator=op_name,
                parent_hashes=parent_hashes,
                best_lr=float(res["best_lr"]),
            )
            improved_global = obj_score > best_objective + 1e-12
            if best_program is None or improved_global:
                best_objective = obj_score
                best_program = prog
                best_eval = res
                stagnation_steps = 0
            else:
                stagnation_steps += 1
            if raw_fit > best_raw_fitness:
                best_raw_fitness = raw_fit

            trajectory.append(
                {
                    "eval": evals_consumed,
                    "elapsed_s": round(time.monotonic() - t0, 4),
                    "raw_fitness": raw_fit,
                    "stability_score": obj_score,
                    "best_raw_fitness": best_raw_fitness,
                    "best_stability_score": best_objective,
                    "qd_coverage": archive.coverage,
                    "op": op_name,
                    "scale_stability": float(surv.get("scale_stability", 1.0)),
                    "horizon_stability": float(surv.get("horizon_stability", 1.0)),
                }
            )
            return inserted, improved_global, prog

        # Phase A: Zero-prior Farthest-Point Diverse Initialization (ONE fused Rust Rayon screen!)
        if cfg.protocol == "compute_budget":
            init_target = min(cfg.batch_size, cfg.eval_budget)
            if not NATIVE_AVAILABLE and cfg.time_budget_s is not None:
                # In slower pure-Python fallback, scale init batch to respect tight wall-clock budgets
                init_target = min(init_target, max(1, int(cfg.time_budget_s * 3)))
        else:
            init_target = min(max(10, cfg.eval_budget // 6), 16, cfg.eval_budget)

        raw_pool_size = max(init_target * 3, cfg.init_screen_pool) if cfg.use_diverse_init else init_target * 2
        if not NATIVE_AVAILABLE and cfg.time_budget_s is not None:
            raw_pool_size = min(raw_pool_size, max(4, init_target * 3))
        raw_init = self._generate_raw_batch(
            raw_pool_size,
            rng,
            archive,
            bandit,
            motif_lib,
            counters,
            random_frac=1.0,
            generation=0,
        )
        screen = native_screen_candidates_batch(
            [r[0] for r in raw_init],
            probe,
            seen_egraph_hashes,
            seen_behavioral_hashes,
            check_scale_invariance=cfg.use_scale_invariance_probe,
            workers=cfg.workers,
        )
        counters["algebraic_dups"] += int(screen["algebraic_dups"])
        counters["probe_failures"] += int(screen["probe_failures"])
        counters["scale_probe_rejections"] += int(screen["scale_probe_rejections"])
        counters["behavioral_dups"] += int(screen["behavioral_dups"])

        init_survivors = screen["survivors"]
        if cfg.use_diverse_init and len(init_survivors) > init_target:
            selected_init = _farthest_point_select(init_survivors, init_target)
        else:
            selected_init = init_survivors[:init_target]

        for s in selected_init:
            seen_egraph_hashes.add(str(s["egraph_hash"]))
            seen_behavioral_hashes.add(str(s["behavioral_hash"]))

        if selected_init:
            if cfg.protocol == "compute_budget" and not NATIVE_AVAILABLE and cfg.time_budget_s is not None:
                for s in selected_init:
                    if evals_consumed > 0 and (time.monotonic() - t0) >= cfg.time_budget_s:
                        break
                    res = native_eval_programs_json_batch(
                        [s["canonical_json"]],
                        tasks,
                        lr_grid=cfg.lr_grid,
                        workers=1,
                        use_simd=cfg.use_simd,
                    )[0]
                    evals_consumed += 1
                    _record_eval(s, res, "init_random", ())
            else:
                init_results = native_eval_programs_json_batch(
                    [s["canonical_json"] for s in selected_init],
                    tasks,
                    lr_grid=cfg.lr_grid,
                    workers=cfg.workers if cfg.protocol == "compute_budget" else 1,
                    use_simd=cfg.use_simd,
                )
                for s, res in zip(selected_init, init_results):
                    evals_consumed += 1
                    _record_eval(s, res, "init_random", ())

        # Fallback if initialization yielded nothing
        if best_program is None or best_eval is None:
            fb_prog = random_program(rng, name="v7_fallback")
            fb_pr = native_behavioral_probe(fb_prog, probe, check_scale_invariance=False)
            fb_res = native_eval_task_suite(fb_prog, tasks, lr_grid=cfg.lr_grid, use_simd=cfg.use_simd)
            evals_consumed += 1
            fb_surv = {
                "orig_idx": 0,
                "canonical_json": json.dumps(fb_prog.to_dict(), separators=(",", ":")),
                "egraph_hash": fb_prog.structural_hash(),
                "behavioral_hash": fb_pr.get("behavioral_hash") or "fallback",
                "descriptor": fb_pr.get("descriptor", [0.0, 0.0, 0.0, 0.0]),
                "scale_stability": fb_pr.get("scale_stability", 0.5),
                "horizon_stability": fb_pr.get("horizon_stability", 0.5),
                "aniso_equalization": fb_pr.get("aniso_equalization", 0.5),
                "features": extract_behavioral_features(fb_prog, fb_pr).tolist(),
                "total_nodes": fb_prog.total_nodes(),
                "_program": fb_prog,
            }
            _record_eval(fb_surv, fb_res, "fallback", ())

        # Phase B: Fused Rust-Screened Multi-Task Surrogate QD Loop
        def _filter_semantic_dups(survs: list[dict[str, Any]], *, record_survivors: bool = False) -> list[dict[str, Any]]:
            if fp_index is None or not survs:
                return survs
            kept: list[dict[str, Any]] = []
            for s in survs:
                is_dup, _, _ = fp_index.is_near_duplicate(
                    s,
                    s["features"],
                    record_if_novel=record_survivors,
                    key=str(s.get("egraph_hash", "")),
                )
                if is_dup:
                    counters["semantic_fingerprint_dups"] += 1
                else:
                    kept.append(s)
            return kept if kept else survs[:1]

        def _score_survivor(surv: dict[str, Any]) -> float:
            desc = tuple(float(v) for v in surv["descriptor"])
            niche = archive.descriptor_to_niche((desc[0], desc[1], desc[2], desc[3]))
            is_empty = niche not in archive.niches
            acq, mu_pred, sigma_pred = surrogate.score_candidate(
                np.asarray(surv["features"], dtype=np.float64),
                is_empty_niche=is_empty,
                novelty_gamma=cfg.novelty_gamma,
                deficit_gamma=cfg.deficit_gamma,
                complexity_norm=float(desc[0]),
            )
            if voi_selector is not None:
                nov = cfg.novelty_gamma if is_empty else 0.0
                est_deficit = max(
                    0.0,
                    (float(acq) - float(mu_pred) - float(surrogate.beta) * float(sigma_pred) - nov)
                    / max(1e-6, cfg.deficit_gamma),
                )
                voi_res = voi_selector.score(
                    mu=float(mu_pred),
                    sigma=float(sigma_pred),
                    best_y=max(0.0, best_objective),
                    total_nodes=int(surv.get("total_nodes", 10)),
                    features=surv["features"],
                    deficit_bonus=est_deficit,
                    is_empty_niche=is_empty,
                )
                return voi_res["voi_score"]
            return acq

        if cfg.protocol == "eval_budget":
            max_outer = max(20, cfg.eval_budget * 3)
            outer_iters = 0
            while _budget_remaining() and outer_iters < max_outer:
                outer_iters += 1
                generation += 1

                if (evals_consumed - last_sleep_eval) >= active_policy.sleep_interval:
                    _fast_sleep_extract(motif_lib, archive.entries(), top_k=24, min_distinct_niches=2)
                    if typed_motif_lib is not None:
                        typed_motif_lib.ingest_entries(archive.entries(), top_k=16)
                    last_sleep_eval = evals_consumed
                if adv_mgr is not None and generation % 5 == 0 and archive.niches:
                    adv_mgr.evolve_challenge_step([e.program for e in archive.top_k(4)], workers=min(2, cfg.workers))

                use_pool = cfg.use_surrogate_pool and surrogate.n_samples >= cfg.surrogate_warmup
                raw_n = cfg.pool_size if use_pool else 4
                rand_frac = 0.45 if stagnation_steps >= 8 else 0.25
                raw_batch = self._generate_raw_batch(
                    raw_n,
                    rng,
                    archive,
                    bandit,
                    motif_lib,
                    counters,
                    random_frac=rand_frac,
                    generation=generation,
                    typed_motif_lib=typed_motif_lib,
                    comp_synth=comp_synth,
                )
                scr = native_screen_candidates_batch(
                    [r[0] for r in raw_batch],
                    probe,
                    seen_egraph_hashes,
                    seen_behavioral_hashes,
                    check_scale_invariance=cfg.use_scale_invariance_probe,
                    workers=cfg.workers,
                )
                counters["algebraic_dups"] += int(scr["algebraic_dups"])
                counters["probe_failures"] += int(scr["probe_failures"])
                counters["scale_probe_rejections"] += int(scr["scale_probe_rejections"])
                counters["behavioral_dups"] += int(scr["behavioral_dups"])
                survivors = _filter_semantic_dups(scr["survivors"], record_survivors=False)
                if not survivors:
                    continue

                if use_pool and len(survivors) > 1:
                    counters["surrogate_screened"] += len(survivors)
                    chosen = max(survivors, key=_score_survivor)
                    if voi_selector is not None:
                        top_v = _score_survivor(chosen)
                        voi_selector.record_batch_top_voi(top_v, evals_consumed)
                else:
                    chosen = survivors[0]
                if fp_index is not None:
                    fp_index.is_near_duplicate(chosen, chosen["features"], record_if_novel=True, key=str(chosen["egraph_hash"]))

                _, op_name, p_hashes, parent_eh = raw_batch[int(chosen["orig_idx"])]
                seen_egraph_hashes.add(str(chosen["egraph_hash"]))
                seen_behavioral_hashes.add(str(chosen["behavioral_hash"]))

                res = native_eval_programs_json_batch(
                    [chosen["canonical_json"]],
                    tasks,
                    lr_grid=cfg.lr_grid,
                    workers=1,
                    use_simd=cfg.use_simd,
                )[0]
                evals_consumed += 1
                inserted, improved_global, chosen_prog = _record_eval(chosen, res, op_name, p_hashes)

                reward = 1.0 if improved_global else (0.4 if inserted else -0.05)
                if op_name in op_attempts:
                    op_attempts[op_name] += 1
                    if inserted or improved_global:
                        op_successes[op_name] += 1
                if op_name in ("mutate_subtree", "mutate_point", "crossover", "egraph_rewrite", "motif_inject"):
                    bandit.update(op_name, reward)
                if parent_eh is not None:
                    archive.update_curiosity(parent_eh, 0.25 if inserted else -0.05)

                # Budget-accounted memetic logit-space constant refinement on late global improvements
                if (
                    cfg.use_constant_polish
                    and cfg.use_memetic_polish
                    and self.policy.polish_max_evals > 0
                    and evals_consumed < cfg.eval_budget
                    and evals_consumed >= max(20, cfg.eval_budget // 3)
                    and improved_global
                    and rng.random() < self.policy.polish_prob
                    and (cfg.time_budget_s is None or (time.monotonic() - t0) < cfg.time_budget_s)
                ):
                    p_budget = min(self.policy.polish_max_evals, cfg.eval_budget - evals_consumed)
                    p_variants = _propose_constant_perturbations(chosen_prog, rng, n_variants=p_budget * 2)
                    if p_variants:
                        p_scr = native_screen_candidates_batch(
                            p_variants,
                            probe,
                            seen_egraph_hashes,
                            seen_behavioral_hashes,
                            check_scale_invariance=cfg.use_scale_invariance_probe,
                            workers=cfg.workers,
                        )
                        p_survs = p_scr["survivors"][:p_budget]
                        for ps in p_survs:
                            seen_egraph_hashes.add(str(ps["egraph_hash"]))
                            seen_behavioral_hashes.add(str(ps["behavioral_hash"]))
                        if p_survs:
                            p_results = native_eval_programs_json_batch(
                                [ps["canonical_json"] for ps in p_survs],
                                tasks,
                                lr_grid=cfg.lr_grid,
                                workers=1,
                                use_simd=cfg.use_simd,
                            )
                            for ps, pres in zip(p_survs, p_results):
                                evals_consumed += 1
                                _record_eval(ps, pres, f"{op_name}+memetic", (str(chosen["egraph_hash"]),))
        else:
            # compute_budget mode: fused Rust Rayon screen + Rayon batch eval (ASHA off by default!)
            assert cfg.time_budget_s is not None
            while _budget_remaining():
                generation += 1
                if (evals_consumed - last_sleep_eval) >= active_policy.sleep_interval:
                    _fast_sleep_extract(motif_lib, archive.entries(), top_k=24, min_distinct_niches=2)
                    if typed_motif_lib is not None:
                        typed_motif_lib.ingest_entries(archive.entries(), top_k=16)
                    last_sleep_eval = evals_consumed
                if adv_mgr is not None and generation % 4 == 0 and archive.niches:
                    adv_mgr.evolve_challenge_step([e.program for e in archive.top_k(4)], workers=min(2, cfg.workers))

                use_asha = cfg.use_asha_screening and (time.monotonic() - t0) < cfg.time_budget_s * 0.85
                batch_need = (cfg.batch_size * 2) if use_asha else cfg.batch_size
                pool_mult = 2 if (cfg.use_surrogate_pool and surrogate.n_samples >= cfg.surrogate_warmup) else 1
                raw_n = max(batch_need * pool_mult + 8, cfg.pool_size)
                rand_frac = 0.40 if stagnation_steps >= 12 else 0.20

                raw_batch = self._generate_raw_batch(
                    raw_n,
                    rng,
                    archive,
                    bandit,
                    motif_lib,
                    counters,
                    random_frac=rand_frac,
                    generation=generation,
                    typed_motif_lib=typed_motif_lib,
                    comp_synth=comp_synth,
                )
                if (time.monotonic() - t0) >= cfg.time_budget_s:
                    break

                scr = native_screen_candidates_batch(
                    [r[0] for r in raw_batch],
                    probe,
                    seen_egraph_hashes,
                    seen_behavioral_hashes,
                    check_scale_invariance=cfg.use_scale_invariance_probe,
                    workers=cfg.workers,
                )
                counters["algebraic_dups"] += int(scr["algebraic_dups"])
                counters["probe_failures"] += int(scr["probe_failures"])
                counters["scale_probe_rejections"] += int(scr["scale_probe_rejections"])
                counters["behavioral_dups"] += int(scr["behavioral_dups"])
                survivors = _filter_semantic_dups(scr["survivors"], record_survivors=False)
                if not survivors or (time.monotonic() - t0) >= cfg.time_budget_s:
                    break

                if len(survivors) > batch_need:
                    counters["surrogate_screened"] += len(survivors)
                    survivors.sort(key=_score_survivor, reverse=True)
                    selected_batch = survivors[:batch_need]
                    if voi_selector is not None and selected_batch:
                        voi_selector.record_batch_top_voi(_score_survivor(selected_batch[0]), evals_consumed)
                else:
                    selected_batch = survivors

                for s in selected_batch:
                    seen_egraph_hashes.add(str(s["egraph_hash"]))
                    seen_behavioral_hashes.add(str(s["behavioral_hash"]))
                    if fp_index is not None:
                        fp_index.is_near_duplicate(s, s["features"], record_if_novel=True, key=str(s["egraph_hash"]))

                if use_asha and len(selected_batch) >= 4:
                    r1_results = native_eval_programs_json_batch(
                        [s["canonical_json"] for s in selected_batch],
                        tasks,
                        lr_grid=cfg.lr_grid,
                        max_steps_override=cfg.asha_rung1_steps,
                        workers=cfg.workers,
                        use_simd=cfg.use_simd,
                    )
                    counters["asha_rung1_evals"] += len(selected_batch)
                    if (time.monotonic() - t0) >= cfg.time_budget_s:
                        break
                    k_promote = max(2, min(cfg.batch_size // 2, len(selected_batch) // 2))
                    ranked_idx = sorted(
                        range(len(selected_batch)),
                        key=lambda i: float(r1_results[i]["fitness"]),
                        reverse=True,
                    )[:k_promote]
                    promoted = [selected_batch[i] for i in ranked_idx]
                    counters["asha_promoted"] += len(promoted)
                else:
                    promoted = selected_batch[: max(1, min(cfg.batch_size, cfg.eval_budget - evals_consumed))]

                remaining_cap = cfg.eval_budget - evals_consumed
                if remaining_cap <= 0:
                    break
                promoted = promoted[:remaining_cap]

                full_results = native_eval_programs_json_batch(
                    [s["canonical_json"] for s in promoted],
                    tasks,
                    lr_grid=cfg.lr_grid,
                    workers=cfg.workers,
                    use_simd=cfg.use_simd,
                )
                for s, res in zip(promoted, full_results):
                    evals_consumed += 1
                    _, op_name, p_hashes, parent_eh = raw_batch[int(s["orig_idx"])]
                    inserted, improved_global, _ = _record_eval(s, res, op_name, p_hashes)
                    reward = 1.0 if improved_global else (0.4 if inserted else -0.05)
                    if op_name in op_attempts:
                        op_attempts[op_name] += 1
                        if inserted or improved_global:
                            op_successes[op_name] += 1
                    if op_name in ("mutate_subtree", "mutate_point", "crossover", "egraph_rewrite", "motif_inject"):
                        bandit.update(op_name, reward)
                    if parent_eh is not None:
                        archive.update_curiosity(parent_eh, 0.25 if inserted else -0.05)

                # Budget-accounted Rust-batched memetic continuous constant refinement
                if (
                    cfg.use_memetic_polish
                    and cfg.protocol == "compute_budget"
                    and (generation % 4 == 0)
                    and archive.best_entry is not None
                    and evals_consumed + 2 < cfg.eval_budget
                    and (time.monotonic() - t0) < cfg.time_budget_s * 0.92
                ):
                    elite_entries = archive.top_k(2)
                    p_variants: list[AlgIRProgram] = []
                    p_parents: list[str] = []
                    per_e = max(2, cfg.batch_size // max(1, len(elite_entries)))
                    for el in elite_entries:
                        vs = _propose_constant_perturbations(el.program, rng, n_variants=per_e)
                        for vprog in vs:
                            p_variants.append(vprog)
                            p_parents.append(el.egraph_hash)
                    if p_variants and (time.monotonic() - t0) < cfg.time_budget_s:
                        p_scr = native_screen_candidates_batch(
                            p_variants,
                            probe,
                            seen_egraph_hashes,
                            seen_behavioral_hashes,
                            check_scale_invariance=cfg.use_scale_invariance_probe,
                            workers=cfg.workers,
                        )
                        p_survs = p_scr["survivors"][: min(cfg.batch_size, cfg.eval_budget - evals_consumed)]
                        for ps in p_survs:
                            seen_egraph_hashes.add(str(ps["egraph_hash"]))
                            seen_behavioral_hashes.add(str(ps["behavioral_hash"]))
                        if p_survs and (time.monotonic() - t0) < cfg.time_budget_s:
                            p_results = native_eval_programs_json_batch(
                                [ps["canonical_json"] for ps in p_survs],
                                tasks,
                                lr_grid=cfg.lr_grid,
                                workers=cfg.workers,
                                use_simd=cfg.use_simd,
                            )
                            for ps, pres in zip(p_survs, p_results):
                                evals_consumed += 1
                                peh = p_parents[int(ps["orig_idx"])]
                                _record_eval(ps, pres, "memetic_const", (peh,))

        elapsed = time.monotonic() - t0
        assert best_program is not None and best_eval is not None

        selected_program = best_program
        validation_report: Optional[dict[str, Any]] = None
        if validation_tasks is not None and len(validation_tasks) > 0:
            val_sel = self._select_validation_winner(
                archive,
                best_program,
                validation_tasks,
                adv_mgr=adv_mgr,
                adversarial_blend_weight=cfg.adversarial_blend_weight,
            )
            selected_program = val_sel["selected_program"]
            validation_report = {
                "selected_program_name": selected_program.name,
                "validation_fitness": float(val_sel["selected_validation_eval"]["fitness"]),
                "validation_best_lr": float(val_sel["selected_validation_eval"]["best_lr"]),
                "validation_eval": val_sel["selected_validation_eval"],
                "candidates_evaluated": val_sel["candidates_evaluated"],
                "validation_candidates": val_sel["validation_candidates"],
            }

        if meta_policy_mgr is not None and meta_policy_mgr.ledger is not None:
            op_rates = {
                op: (op_successes[op] / max(1, op_attempts[op])) if op_attempts[op] > 0 else 0.2
                for op in OPERATOR_NAMES
            }
            val_fit_rec = float(validation_report["validation_fitness"]) if validation_report else float(best_eval["fitness"])
            meta_policy_mgr.ledger.append(
                episode_id=f"ep_seed{cfg.seed}_{cfg.protocol}",
                protocol=cfg.protocol,
                policy=active_policy,
                op_success_rates=op_rates,
                validation_fitness=val_fit_rec,
                best_discovery_fitness=float(best_eval["fitness"]),
                evals_consumed=evals_consumed,
                rolled_back=False,
            )

        ood_report: Optional[dict[str, Any]] = None
        if ood_suite is not None:
            if validation_report is not None and "validation_best_lr" in validation_report:
                frozen_lr = float(validation_report["validation_best_lr"])
                frozen_lr_source = "validation"
            else:
                frozen_lr = float(best_eval["best_lr"])
                frozen_lr_source = "discovery"
            ood_tasks = ood_suite.open_tasks(ood_suite.token)
            ood_eval = native_eval_task_suite(
                selected_program,
                ood_tasks,
                lr_grid=cfg.lr_grid,
                fixed_lr=frozen_lr,
                use_simd=cfg.use_simd,
            )
            ood_report = {
                "sealed_ood_fitness": float(ood_eval["fitness"]),
                "sealed_ood_best_lr": float(ood_eval["best_lr"]),
                "frozen_lr": frozen_lr,
                "frozen_lr_source": frozen_lr_source,
                "sealed_ood_eval": ood_eval,
                "ood_suite_opened_once": ood_suite.is_opened,
            }

        return {
            "method": "AMDE_V7_Compute" if cfg.protocol == "compute_budget" else "AMDE_V7",
            "protocol": cfg.protocol,
            "native_rust_active": bool(NATIVE_AVAILABLE),
            "cuda_used": False,
            "config": cfg.to_dict(),
            "best_program": selected_program,
            "best_discovery_program": best_program,
            "best_eval": best_eval,
            "best_fitness": float(best_eval["fitness"]),
            "best_stability_score": round(float(best_objective), 6),
            "evals_consumed": evals_consumed,
            "algebraic_dups_eliminated": counters["algebraic_dups"],
            "behavioral_dups_eliminated": counters["behavioral_dups"],
            "probe_failures": counters["probe_failures"],
            "scale_probe_rejections": counters["scale_probe_rejections"],
            "surrogate_screened": counters["surrogate_screened"],
            "asha_rung1_evals": counters["asha_rung1_evals"],
            "asha_promoted": counters["asha_promoted"],
            "motifs_extracted": len(motif_lib.motifs),
            "motifs_used": motif_lib.uses_count,
            "qd_coverage": archive.coverage,
            "qd_score": archive.qd_score,
            "elapsed_s": round(elapsed, 4),
            "evals_per_sec": round(evals_consumed / max(1e-6, elapsed), 3),
            "top_programs": _select_pareto_diverse_top_k(archive, selected_program, k=5),
            "trajectory": trajectory,
            "validation": validation_report,
            "sealed_ood": ood_report,
            "omega_tracks": {
                "track_7_1_voi": voi_selector.summary() if voi_selector is not None else None,
                "track_7_2_semantic_fp_dups": counters["semantic_fingerprint_dups"],
                "track_7_3_adversarial": adv_mgr.summary() if adv_mgr is not None else None,
                "track_7_4_compositional": comp_synth.summary() if comp_synth is not None else None,
                "track_7_4_typed_motifs": typed_motif_lib.total_motifs() if typed_motif_lib is not None else 0,
                "track_7_5_meta_policy": meta_info,
            },
            "search_telemetry": {
                "initial_population_size": len(selected_init),
                "evolutionary_generations": generation,
                "mutation_count": counters["mutation_count"],
                "crossover_count": counters["crossover_count"],
                "random_proposals": counters["random_proposals"],
                "unique_evaluated_candidates": evals_consumed,
                "duplicate_proposals": counters["algebraic_dups"] + counters["behavioral_dups"],
                "valid_objective_evaluations": evals_consumed,
                "actual_wall_time_s": round(elapsed, 4),
                "budget_overrun": bool(
                    cfg.protocol == "compute_budget"
                    and cfg.time_budget_s is not None
                    and elapsed > float(cfg.time_budget_s) + max(1.0, float(cfg.time_budget_s) * 0.35)
                ),
            },
        }
