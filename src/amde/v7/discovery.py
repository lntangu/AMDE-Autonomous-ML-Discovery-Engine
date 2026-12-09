"""AMDE 7.0 Stability-Regularized Behavioral-UCB Discovery Engine.

Strict scientific fairness invariants:
- Zero-prior search: NEVER seeds Adam/Lion/RMSProp into initial populations.
- Strict separation between `eval_budget` (matched full-evaluation count, ASHA off)
  and `compute_budget` (matched wall-clock seconds, Rust Rayon + optional 2-rung ASHA).
- Zero test leakage: `SealedOODSuite` is NEVER accessed during discovery or validation
  selection; if provided, it is opened strictly once at the end for final evaluation.
- Exact raw V6 fitness is always recorded alongside V7's stability-regularized score so
  all comparisons against V6 and classical baselines use the identical evaluation metric.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

import numpy as np

from amde.v6.benchmarks import OptimizationTask, SealedOODSuite
from amde.v6.ir import AlgIRProgram, IRNode
from amde.v6.meta_policy import OnlineOperatorBandit, SearchPolicyGenome
from amde.v6.operators import (
    crossover,
    egraph_rewrite_mutate,
    motif_inject,
    mutate_point,
    mutate_subtree,
    polish_constants,
    random_program,
)
from amde.v6.qd_archive import BehavioralMAPElites, BehavioralProbe, MotifLibrary

from .native import (
    NATIVE_AVAILABLE,
    native_behavioral_probe,
    native_egraph_canonicalize,
    native_eval_batch,
    native_eval_task_suite,
)

_OP_FAMILY_INDEX: dict[str, int] = {
    "add": 0,
    "sub": 0,
    "neg": 0,
    "mul": 1,
    "square": 1,
    "div": 2,
    "safe_div": 2,
    "inv_sqrt": 3,
    "sqrt": 3,
    "pow": 3,
    "sign": 4,
    "tanh": 4,
    "clip": 4,
    "abs": 5,
    "max": 5,
    "min": 5,
    "ema": 6,
    "lerp": 6,
}


@dataclass(frozen=True)
class V7DiscoveryConfig:
    """Explicit, serializable configuration for an AMDE V7 discovery run."""

    protocol: str = "eval_budget"  # "eval_budget" | "compute_budget"
    eval_budget: int = 60
    time_budget_s: Optional[float] = None
    seed: int = 42
    pool_size: int = 12
    surrogate_warmup: int = 12
    ucb_beta: float = 0.35
    batch_size: int = 8
    workers: int = 4
    use_asha_screening: bool = True
    asha_rung1_steps: int = 25
    validation_top_k: int = 8
    use_scale_invariance_probe: bool = True
    use_stability_regularization: bool = True
    use_surrogate_pool: bool = True
    use_constant_polish: bool = True
    use_simd: bool = True
    lr_grid: tuple[float, ...] = (0.003, 0.01, 0.03, 0.1)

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_stability_score(eval_res: dict[str, Any], total_nodes: int) -> dict[str, float]:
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
    # Multiply raw_fitness * lr_robustness so flat-zero programs cannot get a robustness bonus.
    stability_score = (
        0.65 * raw_fitness
        + 0.20 * worst_quartile
        + 0.15 * (raw_fitness * lr_robustness)
        - 0.002 * complexity_norm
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
    """Deterministic 16-D behavioral + structural feature vector for surrogate ranking."""
    desc = probe_result.get("descriptor", [0.0, 0.0, 0.0, 0.0])
    scale_stab = float(probe_result.get("scale_stability", 1.0))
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
        min(1.0, m_nodes / 20.0),
        min(1.0, v_nodes / 20.0),
        min(1.0, d_nodes / 20.0),
        *op_freqs,
    ]
    return np.asarray(vec, dtype=np.float64)


class BehavioralUCBSurrogate:
    """Closed-form Ridge regression + standardized k-NN distance uncertainty UCB scorer."""

    def __init__(self, alpha: float = 1.0, beta: float = 0.35, k_neighbors: int = 5) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.k_neighbors = int(k_neighbors)
        self._xs: list[np.ndarray] = []
        self._ys: list[float] = []
        self._dirty = True
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._x_norm: Optional[np.ndarray] = None
        self._weights: Optional[np.ndarray] = None
        self._bias: float = 0.0
        self._resid_scale: float = 0.1

    @property
    def n_samples(self) -> int:
        return len(self._ys)

    def add_observation(self, features: np.ndarray, target: float) -> None:
        self._xs.append(np.asarray(features, dtype=np.float64))
        self._ys.append(float(target))
        self._dirty = True

    def _fit(self) -> None:
        x_mat = np.vstack(self._xs)
        y_vec = np.asarray(self._ys, dtype=np.float64)
        mean = np.mean(x_mat, axis=0)
        std = np.std(x_mat, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        x_norm = (x_mat - mean) / std
        y_mean = float(np.mean(y_vec))
        y_centered = y_vec - y_mean
        dim = x_norm.shape[1]
        gram = x_norm.T @ x_norm + self.alpha * np.eye(dim, dtype=np.float64)
        rhs = x_norm.T @ y_centered
        try:
            weights = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            weights = np.zeros(dim, dtype=np.float64)
        preds = x_norm @ weights + y_mean
        resid = float(np.std(y_vec - preds))
        self._mean = mean
        self._std = std
        self._x_norm = x_norm
        self._weights = weights
        self._bias = y_mean
        self._resid_scale = max(0.03, min(0.5, resid))
        self._dirty = False

    def score_ucb(self, features: np.ndarray) -> tuple[float, float, float]:
        """Returns (ucb, predicted_mean, uncertainty)."""
        if len(self._ys) < 4:
            return (0.5, 0.5, 0.5)
        if self._dirty:
            self._fit()
        assert self._mean is not None and self._std is not None
        assert self._x_norm is not None and self._weights is not None

        z = (np.asarray(features, dtype=np.float64) - self._mean) / self._std
        pred = float(np.clip(z @ self._weights + self._bias, 0.0, 1.2))
        dists = np.linalg.norm(self._x_norm - z[None, :], axis=1)
        k = min(self.k_neighbors, len(dists))
        if k < len(dists):
            nearest = np.partition(dists, k - 1)[:k]
        else:
            nearest = dists
        # Normalize distance in sqrt(dim) units into [0, 1]
        dist_norm = float(np.mean(nearest)) / math.sqrt(float(z.size))
        uncert = self._resid_scale * min(2.0, dist_norm)
        return (pred + self.beta * uncert, pred, uncert)


@dataclass
class _CandidateProposal:
    program: AlgIRProgram
    egraph_hash: str
    probe: dict[str, Any]
    features: np.ndarray
    op_name: str
    parent_hashes: tuple[str, ...]
    parent_egraph_hash: Optional[str]


class AMDEV7DiscoveryEngine:
    """AMDE 7.0 autonomous optimizer discovery engine built on Rust native execution."""

    def __init__(
        self,
        config: Optional[V7DiscoveryConfig] = None,
        *,
        policy: Optional[SearchPolicyGenome] = None,
    ) -> None:
        self.config = config if config is not None else V7DiscoveryConfig()
        self.policy = policy if policy is not None else SearchPolicyGenome.default()

    def _propose_one(
        self,
        rng: random.Random,
        archive: BehavioralMAPElites,
        bandit: OnlineOperatorBandit,
        motif_lib: MotifLibrary,
        probe: BehavioralProbe,
        seen_egraph_hashes: set[str],
        seen_behavioral_hashes: set[str],
        counters: dict[str, int],
        *,
        force_random: bool = False,
        generation: int = 0,
    ) -> Optional[_CandidateProposal]:
        parent_entry = None if force_random else archive.sample_parent(
            rng,
            curiosity_weight=self.policy.curiosity_weight,
            fitness_weight=self.policy.fitness_weight,
            uniform_weight=self.policy.uniform_weight,
        )
        if parent_entry is None:
            cand = random_program(rng, name=f"v7_rand_{generation}_{counters['proposals']}")
            op_name = "init_random" if force_random else "random"
            counters["random_proposals"] += 1
            p_hashes: tuple[str, ...] = ()
            parent_eh: Optional[str] = None
        else:
            allow_m = bool(motif_lib.motifs)
            op_name = bandit.select(rng, allow_motif=allow_m)
            p1 = parent_entry.program
            p_hashes = (parent_entry.egraph_hash,)
            parent_eh = parent_entry.egraph_hash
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
                cand = egraph_rewrite_mutate(p1, rng)
                counters["mutation_count"] += 1
            elif op_name == "motif_inject":
                cand = motif_inject(p1, motif_lib, rng)
                counters["mutation_count"] += 1
            else:
                cand = mutate_subtree(p1, rng)
                counters["mutation_count"] += 1

        counters["proposals"] += 1
        cand, e_hash = native_egraph_canonicalize(cand)
        if e_hash in seen_egraph_hashes:
            counters["algebraic_dups"] += 1
            if not force_random and parent_eh is not None:
                bandit.update(op_name, -0.04)
                archive.update_curiosity(parent_eh, -0.04)
            return None

        pr = native_behavioral_probe(
            cand,
            probe,
            check_scale_invariance=self.config.use_scale_invariance_probe,
        )
        if not pr.get("valid", False):
            counters["probe_failures"] += 1
            if str(pr.get("failure_reason", "")).startswith("Scale100x"):
                counters["scale_probe_rejections"] += 1
            seen_egraph_hashes.add(e_hash)
            if not force_random and parent_eh is not None:
                bandit.update(op_name, -0.08)
                archive.update_curiosity(parent_eh, -0.08)
            return None

        b_hash = str(pr.get("behavioral_hash", ""))
        if b_hash and b_hash in seen_behavioral_hashes:
            counters["behavioral_dups"] += 1
            seen_egraph_hashes.add(e_hash)
            if not force_random:
                bandit.update(op_name, -0.03)
            return None

        feats = extract_behavioral_features(cand, pr)
        return _CandidateProposal(
            program=cand,
            egraph_hash=e_hash,
            probe=pr,
            features=feats,
            op_name=op_name,
            parent_hashes=p_hashes,
            parent_egraph_hash=parent_eh,
        )

    def _select_validation_winner(
        self,
        archive: BehavioralMAPElites,
        best_program: AlgIRProgram,
        validation_tasks: Sequence[OptimizationTask],
    ) -> dict[str, Any]:
        """Re-evaluate top diverse archive elites on Validation tasks to pick final winner."""
        top_entries = archive.top_k(self.config.validation_top_k)
        cands: list[AlgIRProgram] = []
        seen: set[str] = set()
        for e in top_entries:
            h = e.egraph_hash
            if h not in seen:
                seen.add(h)
                cands.append(e.program)
        if best_program.structural_hash() not in seen and best_program not in cands:
            cands.append(best_program)

        val_results = native_eval_batch(
            cands,
            validation_tasks,
            lr_grid=self.config.lr_grid,
            workers=self.config.workers,
            use_simd=self.config.use_simd,
        )
        best_idx = 0
        best_key = (-1.0, -1.0)
        scored_records: list[dict[str, Any]] = []
        for idx, (prog, vres) in enumerate(zip(cands, val_results)):
            stab = compute_stability_score(vres, prog.total_nodes())
            primary = stab["stability_score"] if self.config.use_stability_regularization else stab["raw_fitness"]
            key = (primary, stab["raw_fitness"])
            scored_records.append(
                {
                    "rank_candidate": idx,
                    "program_name": prog.name,
                    "nodes": prog.total_nodes(),
                    "validation_raw_fitness": stab["raw_fitness"],
                    "validation_stability_score": stab["stability_score"],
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
        rng = random.Random(cfg.seed)
        probe = BehavioralProbe(dim=8)
        archive = BehavioralMAPElites(shape=(4, 4, 3, 3))
        motif_lib = MotifLibrary(max_motifs=24)
        bandit = OnlineOperatorBandit(self.policy.op_weights, eta=self.policy.bandit_eta)
        surrogate = BehavioralUCBSurrogate(alpha=1.0, beta=cfg.ucb_beta, k_neighbors=5)

        seen_egraph_hashes: set[str] = set()
        seen_behavioral_hashes: set[str] = set()
        counters: dict[str, int] = {
            "proposals": 0,
            "algebraic_dups": 0,
            "behavioral_dups": 0,
            "probe_failures": 0,
            "scale_probe_rejections": 0,
            "random_proposals": 0,
            "mutation_count": 0,
            "crossover_count": 0,
            "surrogate_screened": 0,
            "asha_rung1_evals": 0,
            "asha_promoted": 0,
        }

        evals_consumed = 0
        generation = 0
        last_sleep_eval = 0
        best_program: Optional[AlgIRProgram] = None
        best_eval: Optional[dict[str, Any]] = None
        best_objective = -1.0
        best_raw_fitness = -1.0
        trajectory: list[dict[str, Any]] = []

        def _budget_remaining() -> bool:
            if cfg.protocol == "eval_budget":
                if evals_consumed >= cfg.eval_budget:
                    return False
                if cfg.time_budget_s is not None and evals_consumed > 0 and (time.monotonic() - t0) >= cfg.time_budget_s:
                    return False
                return True
            # compute_budget mode
            assert cfg.time_budget_s is not None
            if evals_consumed >= cfg.eval_budget:
                return False
            if evals_consumed > 0 and (time.monotonic() - t0) >= cfg.time_budget_s:
                return False
            return True

        def _record_eval(prop: _CandidateProposal, res: dict[str, Any]) -> tuple[bool, bool]:
            nonlocal best_program, best_eval, best_objective, best_raw_fitness
            stab = compute_stability_score(res, prop.program.total_nodes())
            obj_score = stab["stability_score"] if cfg.use_stability_regularization else stab["raw_fitness"]
            raw_fit = stab["raw_fitness"]
            surrogate.add_observation(prop.features, obj_score)

            desc_tuple = tuple(float(v) for v in prop.probe["descriptor"])
            assert len(desc_tuple) == 4
            inserted, _ = archive.add(
                prop.program,
                egraph_hash=prop.egraph_hash,
                behavioral_hash=str(prop.probe["behavioral_hash"]),
                fitness=obj_score,
                descriptor=(desc_tuple[0], desc_tuple[1], desc_tuple[2], desc_tuple[3]),
                generation=generation,
                operator=prop.op_name,
                parent_hashes=prop.parent_hashes,
                best_lr=float(res["best_lr"]),
            )
            improved_global = obj_score > best_objective + 1e-12
            if best_program is None or improved_global:
                best_objective = obj_score
                best_program = prop.program
                best_eval = res
            if raw_fit > best_raw_fitness:
                best_raw_fitness = raw_fit

            trajectory.append(
                {
                    "eval": evals_consumed,
                    "raw_fitness": raw_fit,
                    "stability_score": obj_score,
                    "best_raw_fitness": best_raw_fitness,
                    "best_stability_score": best_objective,
                    "qd_coverage": archive.coverage,
                    "op": prop.op_name,
                    "scale_stability": float(prop.probe.get("scale_stability", 1.0)),
                }
            )
            return inserted, improved_global

        # Phase A: Zero-prior diverse random initialization
        init_target = min(max(6, cfg.eval_budget // 8), 16, cfg.eval_budget)
        if cfg.protocol == "compute_budget":
            init_target = min(cfg.batch_size, cfg.eval_budget)
        init_props: list[_CandidateProposal] = []
        max_init_attempts = max(60, init_target * 10)
        attempts = 0
        while len(init_props) < init_target and attempts < max_init_attempts:
            if cfg.time_budget_s is not None and attempts > 0 and (time.monotonic() - t0) >= cfg.time_budget_s:
                break
            attempts += 1
            prop = self._propose_one(
                rng,
                archive,
                bandit,
                motif_lib,
                probe,
                seen_egraph_hashes,
                seen_behavioral_hashes,
                counters,
                force_random=True,
                generation=0,
            )
            if prop is not None:
                seen_egraph_hashes.add(prop.egraph_hash)
                seen_behavioral_hashes.add(str(prop.probe["behavioral_hash"]))
                init_props.append(prop)

        if init_props:
            if cfg.protocol == "compute_budget":
                init_results = native_eval_batch(
                    [p.program for p in init_props],
                    tasks,
                    lr_grid=cfg.lr_grid,
                    workers=cfg.workers,
                    use_simd=cfg.use_simd,
                )
            else:
                init_results = [
                    native_eval_task_suite(p.program, tasks, lr_grid=cfg.lr_grid, use_simd=cfg.use_simd)
                    for p in init_props
                ]
            for prop, res in zip(init_props, init_results):
                evals_consumed += 1
                _record_eval(prop, res)

        # Fallback if initialization yielded nothing
        if best_program is None or best_eval is None:
            fb_prog = random_program(rng, name="v7_fallback")
            fb_pr = native_behavioral_probe(fb_prog, probe, check_scale_invariance=False)
            fb_res = native_eval_task_suite(fb_prog, tasks, lr_grid=cfg.lr_grid, use_simd=cfg.use_simd)
            evals_consumed += 1
            fb_prop = _CandidateProposal(
                program=fb_prog,
                egraph_hash=fb_prog.structural_hash(),
                probe={
                    "valid": True,
                    "behavioral_hash": fb_pr.get("behavioral_hash") or "fallback",
                    "descriptor": fb_pr.get("descriptor", [0.0, 0.0, 0.0, 0.0]),
                    "scale_stability": fb_pr.get("scale_stability", 0.5),
                },
                features=extract_behavioral_features(fb_prog, fb_pr),
                op_name="fallback",
                parent_hashes=(),
                parent_egraph_hash=None,
            )
            _record_eval(fb_prop, fb_res)

        # Phase B: Surrogate-Guided Quality-Diversity Discovery Loop
        if cfg.protocol == "eval_budget":
            max_outer = max(20, cfg.eval_budget * 3)
            outer_iters = 0
            while _budget_remaining() and outer_iters < max_outer:
                outer_iters += 1
                generation += 1

                if (evals_consumed - last_sleep_eval) >= self.policy.sleep_interval:
                    motif_lib.sleep_extract(archive.entries(), top_k=24, min_distinct_niches=2)
                    last_sleep_eval = evals_consumed

                use_pool = cfg.use_surrogate_pool and surrogate.n_samples >= cfg.surrogate_warmup
                target_pool = cfg.pool_size if use_pool else 1
                pool: list[_CandidateProposal] = []
                local_seen_eh: set[str] = set()
                local_seen_bh: set[str] = set()
                max_pool_tries = max(12, target_pool * 4)
                tries = 0
                while len(pool) < target_pool and tries < max_pool_tries:
                    tries += 1
                    prop = self._propose_one(
                        rng,
                        archive,
                        bandit,
                        motif_lib,
                        probe,
                        seen_egraph_hashes | local_seen_eh,
                        seen_behavioral_hashes | local_seen_bh,
                        counters,
                        force_random=False,
                        generation=generation,
                    )
                    if prop is not None:
                        local_seen_eh.add(prop.egraph_hash)
                        local_seen_bh.add(str(prop.probe["behavioral_hash"]))
                        pool.append(prop)

                if not pool:
                    continue

                if use_pool and len(pool) > 1:
                    counters["surrogate_screened"] += len(pool)
                    chosen = max(pool, key=lambda p: surrogate.score_ucb(p.features)[0])
                else:
                    chosen = pool[0]

                seen_egraph_hashes.add(chosen.egraph_hash)
                seen_behavioral_hashes.add(str(chosen.probe["behavioral_hash"]))

                res = native_eval_task_suite(chosen.program, tasks, lr_grid=cfg.lr_grid, use_simd=cfg.use_simd)
                evals_consumed += 1
                inserted, improved_global = _record_eval(chosen, res)

                reward = 1.0 if improved_global else (0.4 if inserted else -0.05)
                bandit.update(chosen.op_name, reward)
                if chosen.parent_egraph_hash is not None:
                    archive.update_curiosity(chosen.parent_egraph_hash, 0.25 if inserted else -0.05)

                # Budget-accounted constant polishing on late global improvements
                if (
                    cfg.use_constant_polish
                    and self.policy.polish_max_evals > 0
                    and evals_consumed < cfg.eval_budget
                    and evals_consumed >= max(20, cfg.eval_budget // 3)
                    and improved_global
                    and rng.random() < self.policy.polish_prob
                    and (cfg.time_budget_s is None or (time.monotonic() - t0) < cfg.time_budget_s)
                ):
                    p_budget = min(self.policy.polish_max_evals, cfg.eval_budget - evals_consumed)
                    polished_prog, polished_res, polish_used = polish_constants(
                        chosen.program,
                        lambda p_: native_eval_task_suite(p_, tasks, lr_grid=cfg.lr_grid, use_simd=cfg.use_simd),
                        rng,
                        current_eval=res,
                        max_evals=p_budget,
                    )
                    evals_consumed += polish_used
                    if polish_used > 0 and polished_prog.structural_hash() != chosen.program.structural_hash():
                        p_canon, p_eh = native_egraph_canonicalize(polished_prog)
                        p_pr = native_behavioral_probe(
                            p_canon,
                            probe,
                            check_scale_invariance=cfg.use_scale_invariance_probe,
                        )
                        if p_pr.get("valid", False):
                            seen_egraph_hashes.add(p_eh)
                            seen_behavioral_hashes.add(str(p_pr["behavioral_hash"]))
                            p_prop = _CandidateProposal(
                                program=p_canon,
                                egraph_hash=p_eh,
                                probe=p_pr,
                                features=extract_behavioral_features(p_canon, p_pr),
                                op_name=f"{chosen.op_name}+polish",
                                parent_hashes=(chosen.egraph_hash,),
                                parent_egraph_hash=chosen.egraph_hash,
                            )
                            _record_eval(p_prop, polished_res)
        else:
            # compute_budget mode: bounded Rayon batches + optional 2-rung ASHA screening
            assert cfg.time_budget_s is not None
            while _budget_remaining():
                generation += 1
                if (evals_consumed - last_sleep_eval) >= self.policy.sleep_interval:
                    motif_lib.sleep_extract(archive.entries(), top_k=24, min_distinct_niches=2)
                    last_sleep_eval = evals_consumed

                use_asha = cfg.use_asha_screening and (time.monotonic() - t0) < cfg.time_budget_s * 0.85
                batch_need = (cfg.batch_size * 2) if use_asha else cfg.batch_size
                pool_mult = 2 if (cfg.use_surrogate_pool and surrogate.n_samples >= cfg.surrogate_warmup) else 1
                target_pool = batch_need * pool_mult

                pool = []
                local_seen_eh = set()
                local_seen_bh = set()
                max_tries = target_pool * 4
                tries = 0
                while len(pool) < target_pool and tries < max_tries and (time.monotonic() - t0) < cfg.time_budget_s:
                    tries += 1
                    prop = self._propose_one(
                        rng,
                        archive,
                        bandit,
                        motif_lib,
                        probe,
                        seen_egraph_hashes | local_seen_eh,
                        seen_behavioral_hashes | local_seen_bh,
                        counters,
                        force_random=False,
                        generation=generation,
                    )
                    if prop is not None:
                        local_seen_eh.add(prop.egraph_hash)
                        local_seen_bh.add(str(prop.probe["behavioral_hash"]))
                        pool.append(prop)

                if not pool or (time.monotonic() - t0) >= cfg.time_budget_s:
                    break

                if pool_mult > 1 and len(pool) > batch_need:
                    counters["surrogate_screened"] += len(pool)
                    pool.sort(key=lambda p: surrogate.score_ucb(p.features)[0], reverse=True)
                    selected_batch = pool[:batch_need]
                else:
                    selected_batch = pool[:batch_need]

                for p in selected_batch:
                    seen_egraph_hashes.add(p.egraph_hash)
                    seen_behavioral_hashes.add(str(p.probe["behavioral_hash"]))

                if use_asha and len(selected_batch) >= 4:
                    # Rung 1: short-horizon screening via Rust Rayon
                    r1_results = native_eval_batch(
                        [p.program for p in selected_batch],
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

                full_results = native_eval_batch(
                    [p.program for p in promoted],
                    tasks,
                    lr_grid=cfg.lr_grid,
                    workers=cfg.workers,
                    use_simd=cfg.use_simd,
                )
                for prop, res in zip(promoted, full_results):
                    evals_consumed += 1
                    inserted, improved_global = _record_eval(prop, res)
                    reward = 1.0 if improved_global else (0.4 if inserted else -0.05)
                    bandit.update(prop.op_name, reward)
                    if prop.parent_egraph_hash is not None:
                        archive.update_curiosity(prop.parent_egraph_hash, 0.25 if inserted else -0.05)

        elapsed = time.monotonic() - t0
        assert best_program is not None and best_eval is not None

        # Optional zero-leakage Validation selection
        selected_program = best_program
        validation_report: Optional[dict[str, Any]] = None
        if validation_tasks is not None and len(validation_tasks) > 0:
            val_sel = self._select_validation_winner(archive, best_program, validation_tasks)
            selected_program = val_sel["selected_program"]
            validation_report = {
                "selected_program_name": selected_program.name,
                "validation_fitness": float(val_sel["selected_validation_eval"]["fitness"]),
                "validation_best_lr": float(val_sel["selected_validation_eval"]["best_lr"]),
                "validation_eval": val_sel["selected_validation_eval"],
                "candidates_evaluated": val_sel["candidates_evaluated"],
                "validation_candidates": val_sel["validation_candidates"],
            }

        # Optional single-use Sealed OOD evaluation (strictly post-selection)
        ood_report: Optional[dict[str, Any]] = None
        if ood_suite is not None:
            ood_tasks = ood_suite.open_tasks(ood_suite.token)
            ood_eval = native_eval_task_suite(
                selected_program,
                ood_tasks,
                lr_grid=cfg.lr_grid,
                use_simd=cfg.use_simd,
            )
            ood_report = {
                "sealed_ood_fitness": float(ood_eval["fitness"]),
                "sealed_ood_best_lr": float(ood_eval["best_lr"]),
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
            "top_programs": [e.program for e in archive.top_k(5)] or [selected_program],
            "trajectory": trajectory,
            "validation": validation_report,
            "sealed_ood": ood_report,
            "search_telemetry": {
                "initial_population_size": len(init_props),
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
