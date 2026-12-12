"""Track 7.3: Adversarial Discovery — Co-Evolution of Candidates and Challenge Instances.

Exposes proxy-metric exploitation, brittle learning-rate sensitivity, and high-condition
or drifting instabilities by maintaining an evolving pool of *training-domain* challenge
tasks (`ADV_*`).

Strict Holdout Isolation:
- Challenges reside exclusively inside the `adversarial_train` tier with task IDs prefixed `ADV_`.
- Enforces an assertion rejecting any task whose ID collides with validation, `SealedOODSuite`,
  or confirmatory OOD suites (`OOD*`, `V*`, `C*`).
- Every evolved challenge must pass a calibrated solvability floor evaluated using reference Adam
  so unsolvable / noisy-degenerate instances cannot corrupt the competition.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from amde.v6.benchmarks import OptimizationTask, _make_aniso_quartic, _make_ill_conditioned_quad, _make_rosenbrock
from amde.v6.ir import AlgIRProgram, make_baseline_programs
from amde.v7.native import native_eval_programs_json_batch, native_eval_task_suite


@dataclass(frozen=True)
class ChallengeGenome:
    challenge_id: str
    family: str  # "ill_cond_quad" | "noisy_quad" | "drifting_quad" | "aniso_quartic" | "rosenbrock"
    dim: int
    steps: int
    cond: float
    noise_std: float
    drift_rate: float
    heavy_tail: bool
    seed: int

    def build_task(self) -> OptimizationTask:
        assert self.challenge_id.startswith("ADV_"), "Adversarial task IDs must start with ADV_"
        if self.family in ("ill_cond_quad", "noisy_quad", "drifting_quad"):
            return _make_ill_conditioned_quad(
                self.challenge_id,
                "adversarial_train",
                dim=self.dim,
                cond=self.cond,
                steps=self.steps,
                seed=self.seed,
                noise_std=self.noise_std,
                heavy_tail=self.heavy_tail,
                drift_rate=self.drift_rate,
            )
        if self.family == "aniso_quartic":
            return _make_aniso_quartic(
                self.challenge_id,
                "adversarial_train",
                dim=self.dim,
                steps=self.steps,
                seed=self.seed,
            )
        return _make_rosenbrock(
            self.challenge_id,
            "adversarial_train",
            dim=self.dim,
            steps=self.steps,
            seed=self.seed,
        )

    def to_native_dict(self) -> dict[str, Any]:
        """Serialize ChallengeGenome directly into a Rust NativeTaskSpec dictionary."""
        if self.family == "aniso_quartic":
            rng = np.random.RandomState(self.seed)
            scales = np.geomspace(1.0, max(10.0, self.cond * 0.25), num=self.dim)
            x_star = rng.randn(self.dim) * 0.9
            init_x = x_star + rng.randn(self.dim) * 1.4
            return {
                "kind": "AnisoQuartic",
                "task_id": self.challenge_id,
                "dim": self.dim,
                "steps": self.steps,
                "init_x": init_x.tolist(),
                "scales": scales.tolist(),
                "x_star": x_star.tolist(),
            }
        if self.family == "rosenbrock":
            rng = np.random.RandomState(self.seed)
            init_x = rng.uniform(-1.5, 1.5, size=self.dim)
            return {
                "kind": "Rosenbrock",
                "task_id": self.challenge_id,
                "dim": self.dim,
                "steps": self.steps,
                "init_x": init_x.tolist(),
            }

        rng = np.random.RandomState(self.seed)
        q, _ = np.linalg.qr(rng.randn(self.dim, self.dim))
        eigs = np.geomspace(1.0, self.cond, num=self.dim)
        hess = (q * eigs) @ q.T
        x_star = rng.randn(self.dim) * 1.2
        init_x = x_star + rng.randn(self.dim) * 1.5
        noise_flat: list[float] = []
        if self.noise_std > 0.0:
            srng0 = np.random.RandomState(self.seed)
            srng = np.random.RandomState(self.seed + 17)
            chunks = []
            for s in range(self.steps + 1):
                r_use = srng0 if s == 0 else srng
                if self.heavy_tail:
                    nvec = r_use.standard_t(df=3, size=self.dim) * (self.noise_std * 0.4)
                else:
                    nvec = r_use.randn(self.dim) * self.noise_std
                chunks.append(nvec.astype(np.float64))
            noise_flat = np.concatenate(chunks).tolist()
        return {
            "kind": "Quadratic",
            "task_id": self.challenge_id,
            "dim": self.dim,
            "steps": self.steps,
            "init_x": init_x.tolist(),
            "hess_row_major": np.ascontiguousarray(hess, dtype=np.float64).ravel().tolist(),
            "x_star": x_star.tolist(),
            "drift_rate": float(self.drift_rate),
            "noise_flat": noise_flat,
        }


class _NativeOnlyTaskProxy:
    """Lightweight OptimizationTask proxy carrying prebuilt native_spec + fallback callback."""

    def __init__(self, genome: ChallengeGenome) -> None:
        self.task_id = genome.challenge_id
        self.tier = "adversarial_train"
        self.domain = genome.family
        self.dim = genome.dim
        self.steps = genome.steps
        self.seed = genome.seed
        self._genome = genome
        self._spec = genome.to_native_dict()
        self.init_x = np.asarray(self._spec["init_x"], dtype=np.float64)
        self.provenance_sha256 = hashlib.sha256(str(asdict(genome)).encode("utf-8")).hexdigest()
        self._fallback_task: OptimizationTask | None = None
        self.eval_fn = None

    def loss_and_grad(self, x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        if self._fallback_task is None:
            self._fallback_task = self._genome.build_task()
        return self._fallback_task.loss_and_grad(x, step, srng)

    def to_native_spec_dict(self) -> dict[str, Any]:
        return self._spec


class AdversarialChallengeGenerator:
    """Generates and mutates bounded, Adam-solvable adversarial challenge instances."""

    FAMILIES = ("ill_cond_quad", "noisy_quad", "drifting_quad", "aniso_quartic", "rosenbrock")

    def __init__(self, seed: int = 42, *, adam_solvability_floor: float = 0.35) -> None:
        self.rng = random.Random(seed)
        self.adam_solvability_floor = float(adam_solvability_floor)
        self._adam = make_baseline_programs()["adam"]
        self._counter = 0

    def initial_pool(self) -> list[ChallengeGenome]:
        return [
            ChallengeGenome("ADV_cond800", "ill_cond_quad", dim=10, steps=65, cond=800.0, noise_std=0.0, drift_rate=0.0, heavy_tail=False, seed=4101),
            ChallengeGenome("ADV_heavy_noise", "noisy_quad", dim=10, steps=70, cond=250.0, noise_std=0.30, drift_rate=0.0, heavy_tail=True, seed=4102),
            ChallengeGenome("ADV_drift", "drifting_quad", dim=12, steps=80, cond=180.0, noise_std=0.0, drift_rate=0.015, heavy_tail=False, seed=4103),
            ChallengeGenome("ADV_quartic", "aniso_quartic", dim=10, steps=75, cond=350.0, noise_std=0.0, drift_rate=0.0, heavy_tail=False, seed=4104),
        ]

    def propose_mutation(self, parent: ChallengeGenome) -> ChallengeGenome:
        self._counter += 1
        fam = parent.family if self.rng.random() < 0.7 else self.rng.choice(self.FAMILIES)
        dim = max(8, min(16, parent.dim + self.rng.choice([-2, 0, 2])))
        steps = max(55, min(90, parent.steps + self.rng.choice([-5, 0, 5])))
        cond = max(80.0, min(1500.0, parent.cond * self.rng.uniform(0.75, 1.35)))
        noise_std = 0.0
        drift_rate = 0.0
        heavy = False
        if fam == "noisy_quad":
            noise_std = max(0.10, min(0.42, (parent.noise_std or 0.25) * self.rng.uniform(0.8, 1.25)))
            heavy = self.rng.random() < 0.5
        elif fam == "drifting_quad":
            drift_rate = max(0.005, min(0.025, (parent.drift_rate or 0.012) * self.rng.uniform(0.8, 1.25)))
        return ChallengeGenome(
            challenge_id=f"ADV_evolved_{self._counter}",
            family=fam,
            dim=dim,
            steps=steps,
            cond=round(cond, 2),
            noise_std=round(noise_std, 4),
            drift_rate=round(drift_rate, 5),
            heavy_tail=heavy,
            seed=4200 + self._counter,
        )

    def check_adam_solvable(self, genome: ChallengeGenome, lr_grid: Sequence[float]) -> tuple[bool, float]:
        proxy = _NativeOnlyTaskProxy(genome)
        res = native_eval_task_suite(self._adam, [proxy], lr_grid=lr_grid, use_simd=True)
        fit = float(res["fitness"])
        return (not res.get("diverged_all", True) and fit >= self.adam_solvability_floor), fit


class AdversarialCoEvolutionManager:
    """Co-evolves a bounded adversarial pool exposing brittle candidate optimizers."""

    def __init__(self, *, seed: int = 42, pool_limit: int = 4, lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1)) -> None:
        self.generator = AdversarialChallengeGenerator(seed=seed)
        self.pool_limit = max(2, int(pool_limit))
        self.lr_grid = tuple(float(v) for v in lr_grid)
        self.genomes: list[ChallengeGenome] = self.generator.initial_pool()[: self.pool_limit]
        self.proxies: list[_NativeOnlyTaskProxy] = [_NativeOnlyTaskProxy(g) for g in self.genomes]
        self.challenges_evolved: int = 0
        self.challenges_accepted: int = 0
        self.challenges_rejected_unsolvable: int = 0

    @staticmethod
    def assert_isolated_from_holdouts(task_ids: Sequence[str]) -> None:
        for tid in task_ids:
            if str(tid).startswith(("OOD", "V1_", "V2_", "V3_", "V4_", "C1_", "C2_", "C3_", "C4_", "C5_", "C6_", "C7_", "C8_")):
                raise AssertionError(f"Holdout leakage risk: protected ID {tid!r} passed to adversarial manager")

    def evolve_challenge_step(self, champion_programs: Sequence[AlgIRProgram], workers: int = 2) -> bool:
        """Mutate one challenge and keep it only if Adam solves it AND it discriminates champions."""
        if not champion_programs or not self.genomes:
            return False
        parent = self.generator.rng.choice(self.genomes)
        cand_g = self.generator.propose_mutation(parent)
        self.challenges_evolved += 1

        solvable, adam_fit = self.generator.check_adam_solvable(cand_g, self.lr_grid)
        if not solvable:
            self.challenges_rejected_unsolvable += 1
            return False

        proxy = _NativeOnlyTaskProxy(cand_g)
        c_jsons = [p.canonical_json() if hasattr(p, "canonical_json") else None for p in champion_programs[:4]]
        import json
        prog_jsons = [json.dumps(p.to_dict(), separators=(",", ":")) for p in champion_programs[:4]]
        evals = native_eval_programs_json_batch(prog_jsons, [proxy], lr_grid=self.lr_grid, workers=workers, use_simd=True)
        champ_scores = [float(e["fitness"]) for e in evals]
        spread = max(champ_scores) - min(champ_scores) if len(champ_scores) >= 2 else 0.0
        min_score = min(champ_scores) if champ_scores else 1.0
        # Retain challenge if it stresses at least one champion (adam_fit - min_score > 0.05) or exposes high spread
        if (adam_fit - min_score) > 0.05 or spread > 0.08:
            replace_idx = self.challenges_accepted % len(self.genomes)
            self.genomes[replace_idx] = cand_g
            self.proxies[replace_idx] = proxy
            self.challenges_accepted += 1
            return True
        return False

    def score_candidates(self, canon_progs_json: Sequence[str], *, workers: int = 4) -> list[float]:
        """Return worst-case / CVaR-like adversarial fitness (mean of worst 2 challenges) per candidate."""
        self.assert_isolated_from_holdouts([p.task_id for p in self.proxies])
        if not canon_progs_json or not self.proxies:
            return []
        evals = native_eval_programs_json_batch(
            canon_progs_json,
            self.proxies,
            lr_grid=self.lr_grid,
            workers=workers,
            use_simd=True,
        )
        out: list[float] = []
        for ev in evals:
            per = sorted(float(v.get("score", 0.0)) for v in ev.get("per_task", {}).values())
            if not per:
                out.append(float(ev.get("fitness", 0.0)))
            else:
                k = max(1, len(per) // 2)
                out.append(sum(per[:k]) / k)
        return out

    def summary(self) -> dict[str, Any]:
        return {
            "pool_size": len(self.genomes),
            "challenge_ids": [g.challenge_id for g in self.genomes],
            "challenges_evolved": self.challenges_evolved,
            "challenges_accepted": self.challenges_accepted,
            "challenges_rejected_unsolvable": self.challenges_rejected_unsolvable,
        }
