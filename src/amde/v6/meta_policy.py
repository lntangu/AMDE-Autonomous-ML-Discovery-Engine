"""Versioned Discovery Policy Genome, Online Operator Bandit, and Controlled Meta-Discovery."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence


OPERATOR_NAMES: tuple[str, ...] = (
    "mutate_subtree",
    "mutate_point",
    "crossover",
    "egraph_rewrite",
    "motif_inject",
)


@dataclass(frozen=True)
class SearchPolicyGenome:
    """Controlled, versioned, hash-identified hyperparameterization of SE-QDM's search policy."""

    version: str = "policy-v1"
    op_weights: tuple[float, float, float, float, float] = (0.24, 0.24, 0.18, 0.17, 0.17)
    curiosity_weight: float = 0.35
    fitness_weight: float = 0.45
    uniform_weight: float = 0.20
    polish_prob: float = 0.20
    polish_max_evals: int = 4
    sleep_interval: int = 25
    bandit_eta: float = 0.15
    stagnation_window: int = 20

    def __post_init__(self) -> None:
        if len(self.op_weights) != 5 or any(w < 0.02 for w in self.op_weights):
            raise ValueError("op_weights must have 5 entries >= 0.02")
        if abs(sum(self.op_weights) - 1.0) > 1e-4:
            raise ValueError("op_weights must sum to 1.0")
        s_parent = self.curiosity_weight + self.fitness_weight + self.uniform_weight
        if any(w < 0.0 for w in (self.curiosity_weight, self.fitness_weight, self.uniform_weight)) or abs(s_parent - 1.0) > 1e-4:
            raise ValueError("parent weights must be >= 0 and sum to 1.0")
        if not (0.0 <= self.polish_prob <= 0.6):
            raise ValueError("polish_prob out of [0.0, 0.6]")
        if not (0 <= self.polish_max_evals <= 8):
            raise ValueError("polish_max_evals out of [0, 8]")
        if not (10 <= self.sleep_interval <= 80):
            raise ValueError("sleep_interval out of [10, 80]")
        if not (0.0 <= self.bandit_eta <= 0.5):
            raise ValueError("bandit_eta out of [0.0, 0.5]")
        if not (8 <= self.stagnation_window <= 50):
            raise ValueError("stagnation_window out of [8, 50]")

    @classmethod
    def default(cls) -> "SearchPolicyGenome":
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "op_weights": [round(float(x), 6) for x in self.op_weights],
            "curiosity_weight": round(float(self.curiosity_weight), 6),
            "fitness_weight": round(float(self.fitness_weight), 6),
            "uniform_weight": round(float(self.uniform_weight), 6),
            "polish_prob": round(float(self.polish_prob), 6),
            "polish_max_evals": int(self.polish_max_evals),
            "sleep_interval": int(self.sleep_interval),
            "bandit_eta": round(float(self.bandit_eta), 6),
            "stagnation_window": int(self.stagnation_window),
        }

    def policy_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:16]


def mutate_policy(policy: SearchPolicyGenome, rng: random.Random) -> SearchPolicyGenome:
    """Generates a valid mutated SearchPolicyGenome neighbor."""
    ow = list(policy.op_weights)
    idx = rng.randrange(5)
    ow[idx] = max(0.05, ow[idx] * math.exp(rng.gauss(0.0, 0.45)))
    ow_sum = sum(ow)
    ow_norm = [max(0.03, x / ow_sum) for x in ow]
    ow_sum2 = sum(ow_norm)
    ow_tuple = tuple(round(x / ow_sum2, 6) for x in ow_norm)
    # Fix rounding drift on final element
    ow_list = list(ow_tuple)
    ow_list[-1] = round(1.0 - sum(ow_list[:-1]), 6)

    pw = [policy.curiosity_weight, policy.fitness_weight, policy.uniform_weight]
    p_idx = rng.randrange(3)
    pw[p_idx] = max(0.05, pw[p_idx] * math.exp(rng.gauss(0.0, 0.4)))
    pw_sum = sum(pw)
    c_w = round(pw[0] / pw_sum, 6)
    f_w = round(pw[1] / pw_sum, 6)
    u_w = round(1.0 - c_w - f_w, 6)
    if u_w < 0.0:
        c_w = max(0.05, round(c_w + u_w, 6))
        u_w = round(1.0 - c_w - f_w, 6)

    polish_prob = round(max(0.0, min(0.55, policy.polish_prob + rng.gauss(0.0, 0.08))), 4)
    polish_max = max(0, min(8, policy.polish_max_evals + rng.choice([-2, -1, 0, 1, 2])))
    sleep_iv = max(10, min(60, policy.sleep_interval + rng.choice([-10, -5, 0, 5, 10])))
    bandit_eta = round(max(0.0, min(0.5, policy.bandit_eta + rng.gauss(0.0, 0.06))), 4)
    stag_w = max(8, min(45, policy.stagnation_window + rng.choice([-5, 0, 5])))

    return SearchPolicyGenome(
        version=policy.version,
        op_weights=(ow_list[0], ow_list[1], ow_list[2], ow_list[3], ow_list[4]),
        curiosity_weight=c_w,
        fitness_weight=f_w,
        uniform_weight=u_w,
        polish_prob=polish_prob,
        polish_max_evals=polish_max,
        sleep_interval=sleep_iv,
        bandit_eta=bandit_eta,
        stagnation_window=stag_w,
    )


class OnlineOperatorBandit:
    """Discounted EXP3/softmax bandit adapting operator selection within a discovery run."""

    def __init__(self, prior_weights: tuple[float, ...], eta: float = 0.15) -> None:
        self.names = OPERATOR_NAMES
        self.eta = float(eta)
        self.probs = [float(w) for w in prior_weights]
        s = sum(self.probs)
        self.probs = [p / s for p in self.probs]
        self.counts = [0] * len(self.names)
        self.rewards = [0.0] * len(self.names)

    def select(self, rng: random.Random, *, allow_motif: bool = True) -> str:
        weights = list(self.probs)
        if not allow_motif:
            weights[4] = 0.0
        if sum(weights) <= 0.0:
            weights = [1.0, 1.0, 1.0, 1.0, 0.0 if not allow_motif else 1.0]
        chosen = rng.choices(self.names, weights=weights, k=1)[0]
        return chosen

    def update(self, op_name: str, reward: float) -> None:
        if op_name not in self.names:
            return
        idx = self.names.index(op_name)
        self.counts[idx] += 1
        self.rewards[idx] += float(reward)
        if self.eta <= 0.0:
            return
        r_clipped = max(-0.5, min(1.0, float(reward)))
        self.probs[idx] *= math.exp(self.eta * r_clipped)
        # Floor + normalize to maintain exploration across all operators
        s = sum(self.probs)
        self.probs = [max(0.03, p / s) for p in self.probs]
        s2 = sum(self.probs)
        self.probs = [p / s2 for p in self.probs]


@dataclass
class MetaDiscoveryResult:
    promoted: bool
    status: str
    selected_policy: SearchPolicyGenome
    default_meta_val_score: float
    candidate_meta_val_score: float
    rollback_triggered: bool
    candidates_evaluated: list[dict[str, Any]] = field(default_factory=list)


class ControlledMetaDiscovery:
    """Evolves SearchPolicyGenome on meta_train and gates promotion strictly on meta_val."""

    def __init__(
        self,
        evaluator_fn: Callable[[SearchPolicyGenome, Sequence[Any], int, int], dict[str, Any]],
        *,
        inner_budget: int = 50,
        n_policy_candidates: int = 6,
        meta_seeds: Sequence[int] = (101, 102),
        seed: int = 42,
    ) -> None:
        self.evaluator_fn = evaluator_fn
        self.inner_budget = inner_budget
        self.n_policy_candidates = n_policy_candidates
        self.meta_seeds = list(meta_seeds)
        self.rng = random.Random(seed)

    def _score_policy(self, policy: SearchPolicyGenome, tasks: Sequence[Any]) -> tuple[float, dict[str, float]]:
        seed_scores: list[float] = []
        per_task_acc: dict[str, list[float]] = {t.task_id: [] for t in tasks}
        for s in self.meta_seeds:
            res = self.evaluator_fn(policy, tasks, self.inner_budget, s)
            seed_scores.append(float(res["best_fitness"]))
            for tid, td in res.get("per_task", {}).items():
                if tid in per_task_acc:
                    per_task_acc[tid].append(float(td.get("score", 0.0)))
        mean_per_task = {tid: (sum(v) / len(v) if v else 0.0) for tid, v in per_task_acc.items()}
        return sum(seed_scores) / max(1, len(seed_scores)), mean_per_task

    def run(
        self,
        meta_train_tasks: Sequence[Any],
        meta_val_tasks: Sequence[Any],
        *,
        baseline_policy: Optional[SearchPolicyGenome] = None,
    ) -> MetaDiscoveryResult:
        default_pol = baseline_policy or SearchPolicyGenome.default()
        pool: list[SearchPolicyGenome] = [default_pol]
        while len(pool) < self.n_policy_candidates + 1:
            parent = self.rng.choice(pool)
            pool.append(mutate_policy(parent, self.rng))

        evaluated: list[dict[str, Any]] = []
        for idx, pol in enumerate(pool):
            tr_score, _ = self._score_policy(pol, meta_train_tasks)
            evaluated.append(
                {
                    "index": idx,
                    "policy_hash": pol.policy_hash(),
                    "is_default": idx == 0,
                    "meta_train_score": round(tr_score, 6),
                    "policy": pol,
                }
            )

        non_default = sorted(evaluated[1:], key=lambda r: r["meta_train_score"], reverse=True)
        top_challengers = [row["policy"] for row in non_default[:2]]

        default_val_score, default_val_tasks = self._score_policy(default_pol, meta_val_tasks)
        best_val_score = default_val_score
        best_pol = default_pol
        best_val_tasks = default_val_tasks

        for chal in top_challengers:
            val_score, val_tasks = self._score_policy(chal, meta_val_tasks)
            max_reg = max(
                (default_val_tasks.get(tid, 0.0) - val_tasks.get(tid, 0.0) for tid in default_val_tasks),
                default=0.0,
            )
            if val_score > best_val_score + 1e-4 and max_reg <= 0.05:
                best_val_score = val_score
                best_pol = chal
                best_val_tasks = val_tasks

        promoted = best_pol.policy_hash() != default_pol.policy_hash()
        status = "PROMOTED" if promoted else "REJECTED_ROLLBACK"
        return MetaDiscoveryResult(
            promoted=promoted,
            status=status,
            selected_policy=best_pol,
            default_meta_val_score=round(default_val_score, 6),
            candidate_meta_val_score=round(best_val_score, 6),
            rollback_triggered=not promoted,
            candidates_evaluated=[
                {
                    "index": r["index"],
                    "policy_hash": r["policy_hash"],
                    "is_default": r["is_default"],
                    "meta_train_score": r["meta_train_score"],
                }
                for r in evaluated
            ],
        )

    def gate_policy(
        self,
        candidate_policy: SearchPolicyGenome,
        meta_val_tasks: Sequence[Any],
        *,
        baseline_policy: Optional[SearchPolicyGenome] = None,
    ) -> MetaDiscoveryResult:
        """Independently evaluates candidate_policy vs baseline_policy on meta_val and rolls back on regression."""
        default_pol = baseline_policy or SearchPolicyGenome.default()
        def_score, def_tasks = self._score_policy(default_pol, meta_val_tasks)
        cand_score, cand_tasks = self._score_policy(candidate_policy, meta_val_tasks)
        max_reg = max(
            (def_tasks.get(tid, 0.0) - cand_tasks.get(tid, 0.0) for tid in def_tasks),
            default=0.0,
        )
        promoted = cand_score > def_score + 1e-4 and max_reg <= 0.05
        return MetaDiscoveryResult(
            promoted=promoted,
            status="PROMOTED" if promoted else "REJECTED_ROLLBACK",
            selected_policy=candidate_policy if promoted else default_pol,
            default_meta_val_score=round(def_score, 6),
            candidate_meta_val_score=round(cand_score, 6),
            rollback_triggered=not promoted,
        )
