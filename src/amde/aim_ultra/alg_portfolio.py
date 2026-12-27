"""ALG-002: Unified Multi-Domain Algorithm Portfolio & Matched-Budget Ablation Gates.

Single canonical authority for `SolverArm` and `MultiDomainAlgorithmPortfolio`,
covering:
- `optimizer_ir` (baseline: `baseline_sgd`, plus AlgIR/track solvers)
- `search_policy` (baseline: `baseline_random_search`)
- `numerical_solver` (baseline: `baseline_damped_newton`)
- `constraint_solver` (baseline: `baseline_projected_subgradient`)

Enforces matched-budget Holm-Bonferroni + bootstrap CI entry/removal ablation
gates and non-deletable protected baseline arms.

Strict authority boundary: ALL portfolio solvers are strictly advisory
(`advisory_only=True`, `can_certify=False`, `can_promote=False`). Only
`IndependentVerificationAuthority` certifies candidate programs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import numpy as np

from amde.research.statistics import (
    add_rejections,
    bootstrap_mean_ci,
    holm_bonferroni,
    paired_sign_flip,
)

from .contracts import (
    CanonicalRecord,
    ContractValidationError,
    ExperimentProtocolError,
    SCHEMA_VERSION,
    require_finite_float,
    require_int_not_bool,
    require_non_empty_str,
    scan_forbidden_keys,
)
from .interfaces import ResearchTrackContract
from .ir import make_sgd_program

CANONICAL_PORTFOLIO_DOMAINS: tuple[str, ...] = (
    "optimizer_ir",
    "search_policy",
    "numerical_solver",
    "constraint_solver",
)

PROTECTED_BASELINE_ARM_IDS: frozenset[str] = frozenset(
    {
        "baseline_sgd",
        "baseline_random_search",
        "baseline_damped_newton",
        "baseline_projected_subgradient",
    }
)

_VALID_ARM_STATUSES: frozenset[str] = frozenset(
    {"CANDIDATE", "PROMOTED", "RETAINED", "REJECTED", "REMOVED"}
)


@dataclass(frozen=True)
class SolverArm(CanonicalRecord):
    arm_id: str
    domain: str
    solver_kind: str
    is_baseline: bool = False
    status: str = "CANDIDATE"  # CANDIDATE | PROMOTED | RETAINED | REJECTED | REMOVED
    matched_budget_units: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        require_non_empty_str(self.arm_id, "arm_id")
        require_non_empty_str(self.domain, "domain")
        require_non_empty_str(self.solver_kind, "solver_kind")
        if not isinstance(self.is_baseline, bool):
            raise ContractValidationError("is_baseline must be bool")
        if self.status not in _VALID_ARM_STATUSES:
            raise ContractValidationError(
                f"Invalid SolverArm status {self.status!r}; allowed={sorted(_VALID_ARM_STATUSES)}"
            )
        require_finite_float(self.matched_budget_units, "matched_budget_units", min_value=1e-6)
        meta = dict(self.metadata)
        scan_forbidden_keys(meta)
        object.__setattr__(self, "metadata", meta)


def _default_damped_newton_solver(context: Mapping[str, Any], *, seed: int = 0) -> dict[str, Any]:
    dim = max(1, int(context.get("dim", 4)))
    damping = max(1e-4, float(context.get("damping", 0.1)))
    rng = np.random.default_rng(int(seed))
    x0 = np.asarray(context.get("x0", rng.normal(1.0, 0.5, size=dim)), dtype=np.float64)
    diag_h = np.asarray(context.get("diag_hessian", np.geomspace(1.0, 10.0, x0.size)), dtype=np.float64)
    step = -x0 * (1.0 / (diag_h + damping))
    return {"domain": "numerical_solver", "arm_id": "baseline_damped_newton", "proposal_step": step.tolist()}


def _default_projected_subgrad_solver(context: Mapping[str, Any], *, seed: int = 0) -> dict[str, Any]:
    dim = max(1, int(context.get("dim", 4)))
    bound = max(0.1, float(context.get("box_bound", 1.0)))
    rng = np.random.default_rng(int(seed))
    x0 = np.asarray(context.get("x0", rng.normal(0.0, 1.0, size=dim)), dtype=np.float64)
    g = np.asarray(context.get("grad", x0), dtype=np.float64)
    x_next = np.clip(x0 - 0.1 * g, -bound, bound)
    return {"domain": "constraint_solver", "arm_id": "baseline_projected_subgradient", "feasible_point": x_next.tolist()}


class MultiDomainAlgorithmPortfolio:
    """Unified multi-domain solver registry (`ALG-002`) with Holm-Bonferroni & bootstrap ablation gates."""

    advisory_only: bool = True
    can_certify: bool = False
    can_promote: bool = False

    def __init__(self, *, include_default_baselines: bool = True) -> None:
        self._arms: dict[str, SolverArm] = {}
        self._solvers: dict[str, Any] = {}
        self._gate_history: list[dict[str, Any]] = []
        if include_default_baselines:
            self.register_default_baselines()

    def register_default_baselines(self) -> None:
        defaults = [
            (
                SolverArm("baseline_sgd", "optimizer_ir", "baseline", is_baseline=True, status="RETAINED"),
                lambda ctx, *, seed=0: {"domain": "optimizer_ir", "program": make_sgd_program()},
            ),
            (
                SolverArm("baseline_random_search", "search_policy", "baseline", is_baseline=True, status="RETAINED"),
                lambda ctx, *, seed=0: {"domain": "search_policy", "policy": "uniform_random"},
            ),
            (
                SolverArm("baseline_damped_newton", "numerical_solver", "baseline", is_baseline=True, status="RETAINED"),
                _default_damped_newton_solver,
            ),
            (
                SolverArm("baseline_projected_subgradient", "constraint_solver", "baseline", is_baseline=True, status="RETAINED"),
                _default_projected_subgrad_solver,
            ),
        ]
        for arm, solver in defaults:
            if arm.arm_id not in self._arms:
                self._arms[arm.arm_id] = arm
                self._solvers[arm.arm_id] = solver

    def register_arm(self, arm: SolverArm, solver: Any = None, *, overwrite: bool = False) -> None:
        if not isinstance(arm, SolverArm):
            raise ContractValidationError("arm must be a SolverArm instance")
        if arm.arm_id in PROTECTED_BASELINE_ARM_IDS and not arm.is_baseline:
            raise ExperimentProtocolError(f"Protected baseline arm {arm.arm_id!r} cannot be registered with is_baseline=False")
        if arm.arm_id in self._arms:
            existing = self._arms[arm.arm_id]
            if existing.is_baseline:
                raise ExperimentProtocolError(f"Cannot overwrite protected baseline arm {arm.arm_id!r}")
            if not overwrite:
                raise ExperimentProtocolError(f"Solver arm {arm.arm_id!r} already registered (overwrite=False)")
        self._arms[arm.arm_id] = arm
        if solver is not None:
            self._solvers[arm.arm_id] = solver
        elif overwrite:
            self._solvers.pop(arm.arm_id, None)

    def register_track(self, track: Any, *, domain: str = "portfolio_track", matched_budget_units: float = 1.0) -> None:
        contract: ResearchTrackContract = track.track_contract
        arm = SolverArm(
            arm_id=contract.track_id,
            domain=domain,
            solver_kind="research_track",
            is_baseline=False,
            status="CANDIDATE",
            matched_budget_units=matched_budget_units,
            metadata={"baseline_arm": contract.baseline_arm, "components": list(contract.required_ablation_components)},
        )
        self.register_arm(arm, track, overwrite=True)

    def get_arm(self, arm_id: str) -> SolverArm | None:
        return self._arms.get(arm_id)

    def list_arms(self, *, domain: str | None = None, active_only: bool = False) -> list[SolverArm]:
        arms = list(self._arms.values())
        if domain is not None:
            arms = [a for a in arms if a.domain == domain]
        if active_only:
            arms = [a for a in arms if a.status in ("PROMOTED", "RETAINED") or a.is_baseline]
        return sorted(arms, key=lambda a: (a.domain, not a.is_baseline, a.arm_id))

    def domains(self) -> tuple[str, ...]:
        return tuple(sorted({a.domain for a in self._arms.values()}))

    def remove_arm(self, arm_id: str) -> SolverArm:
        if arm_id not in self._arms:
            raise KeyError(f"Unknown solver arm: {arm_id!r}")
        arm = self._arms[arm_id]
        if arm.is_baseline or arm_id in PROTECTED_BASELINE_ARM_IDS:
            raise ExperimentProtocolError(f"Baseline arm {arm_id!r} is non-deletable")
        updated = SolverArm(
            arm_id=arm.arm_id,
            domain=arm.domain,
            solver_kind=arm.solver_kind,
            is_baseline=False,
            status="REMOVED",
            matched_budget_units=arm.matched_budget_units,
            metadata=arm.metadata,
        )
        self._arms[arm_id] = updated
        return updated

    def gate_history(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._gate_history)

    @staticmethod
    def _validate_matched_budget(b1: float, b2: float, *, label: str) -> None:
        require_finite_float(b1, f"{label}_budget_1", min_value=1e-9)
        require_finite_float(b2, f"{label}_budget_2", min_value=1e-9)
        tol = 1e-6 * max(1.0, abs(b1), abs(b2))
        if abs(b1 - b2) > tol:
            raise ExperimentProtocolError(f"Unmatched compute budget in {label}: {b1} != {b2}")

    @staticmethod
    def _aligned_diffs(
        cand_scores: Mapping[str, float],
        base_scores: Mapping[str, float],
    ) -> tuple[list[str], list[float]]:
        if len(base_scores) < 2:
            raise ExperimentProtocolError("Ablation gate requires at least 2 independent benchmark families")
        c_keys = set(cand_scores.keys())
        b_keys = set(base_scores.keys())
        if c_keys != b_keys:
            raise ExperimentProtocolError(
                f"Benchmark family coverage mismatch: missing={sorted(b_keys - c_keys)}, extra={sorted(c_keys - b_keys)}"
            )
        fams = sorted(b_keys)
        diffs: list[float] = []
        for f in fams:
            raw_c = cand_scores[f]
            raw_b = base_scores[f]
            if isinstance(raw_c, bool) or isinstance(raw_b, bool):
                raise ExperimentProtocolError(f"Boolean score rejected for family {f!r}")
            cv = float(raw_c)
            bv = float(raw_b)
            if not (math.isfinite(cv) and math.isfinite(bv)):
                raise ExperimentProtocolError(f"Non-finite score for family {f!r}")
            diffs.append(cv - bv)
        return fams, diffs

    def evaluate_entry_ablation(
        self,
        candidate_scores_by_arm: Mapping[str, Mapping[str, float]],
        baseline_scores_by_family: Mapping[str, float],
        *,
        baseline_arm_id: str,
        candidate_budgets: Mapping[str, float] | None = None,
        baseline_budget: float = 1.0,
        alpha: float = 0.05,
        min_improvement: float = 0.0,
        max_family_regression: float = 0.02,
        bootstrap_repetitions: int = 2000,
        seed: int = 42,
        require_power_floor: bool = False,
        min_families: int = 2,
    ) -> dict[str, Any]:
        """Matched-budget Holm-Bonferroni + bootstrap CI entry gate for candidate arms.

        Power honesty: `n>=12` is a minimum heuristic floor, NOT a universal guarantee of
        80% power under arbitrary variance/MDE. Results below 12 families are explicitly tagged
        `UNDERPOWERED_EXPLORATORY`.
        """
        if not candidate_scores_by_arm:
            raise ValueError("candidate_scores_by_arm must be non-empty")
        if baseline_arm_id not in self._arms:
            raise KeyError(f"Unknown baseline_arm_id: {baseline_arm_id!r}")
        require_finite_float(alpha, "alpha", min_value=1e-4, max_value=0.25)
        require_finite_float(min_improvement, "min_improvement")
        require_finite_float(max_family_regression, "max_family_regression", min_value=0.0)
        eff_min = max(12 if require_power_floor else 2, require_int_not_bool(min_families, "min_families", min_value=2))

        raw_p: dict[str, float] = {}
        stats_by_arm: dict[str, dict[str, Any]] = {}
        for arm_id, scores in candidate_scores_by_arm.items():
            if arm_id not in self._arms:
                raise KeyError(f"Unknown candidate arm: {arm_id!r}")
            c_budget = (
                float(candidate_budgets[arm_id])
                if candidate_budgets and arm_id in candidate_budgets
                else self._arms[arm_id].matched_budget_units
            )
            self._validate_matched_budget(c_budget, baseline_budget, label=f"entry:{arm_id}")
            fams, diffs = self._aligned_diffs(scores, baseline_scores_by_family)
            if len(fams) < eff_min:
                raise ExperimentProtocolError(
                    f"Ablation gate requires >= {eff_min} independent benchmark families (got {len(fams)})"
                )
            power_tier = (
                "CONFIRMATORY_POWER_FLOOR_MET"
                if len(fams) >= 12
                else "UNDERPOWERED_EXPLORATORY"
            )
            ci_low, ci_high = bootstrap_mean_ci(diffs, repetitions=bootstrap_repetitions, seed=seed, confidence=0.95)
            test = paired_sign_flip(diffs, alternative="greater", seed=seed)
            raw_p[arm_id] = float(test["p_value"])
            stats_by_arm[arm_id] = {
                "n_families": len(fams),
                "power_tier": power_tier,
                "power_floor_note": "n>=12 is a minimum heuristic floor, not a universal statistical guarantee",
                "mean_difference": round(sum(diffs) / len(diffs), 6),
                "min_family_difference": round(min(diffs), 6),
                "_raw_ci_low": float(ci_low),
                "_raw_min_diff": float(min(diffs)),
                "bootstrap_ci_95": [round(ci_low, 6), round(ci_high, 6)],
                "p_value": round(float(test["p_value"]), 6),
                "test_method": test["method"],
            }

        holm = add_rejections(holm_bonferroni(raw_p), alpha=alpha)
        decisions: dict[str, Any] = {}
        for arm_id, st in stats_by_arm.items():
            h = holm[arm_id]
            ci_low = float(st.pop("_raw_ci_low"))
            min_diff = float(st.pop("_raw_min_diff"))
            holm_reject = bool(h["reject"])
            no_catastrophic_regression = min_diff >= -max_family_regression - 1e-12
            promoted = bool(holm_reject and ci_low > min_improvement and no_catastrophic_regression)
            arm = self._arms[arm_id]
            if not arm.is_baseline:
                self._arms[arm_id] = SolverArm(
                    arm_id=arm.arm_id,
                    domain=arm.domain,
                    solver_kind=arm.solver_kind,
                    is_baseline=False,
                    status="PROMOTED" if promoted else "REJECTED",
                    matched_budget_units=arm.matched_budget_units,
                    metadata=arm.metadata,
                )
            reason = (
                "promoted_matched_budget_holm_ci"
                if promoted
                else "regression_guard_failed"
                if not no_catastrophic_regression
                else "insufficient_statistical_support"
            )
            decisions[arm_id] = {
                **st,
                "p_adjusted": round(float(h["p_adjusted"]), 6),
                "holm_reject": holm_reject,
                "promoted": promoted,
                "status": self._arms[arm_id].status,
                "reason": reason,
            }

        report = {
            "gate_type": "entry_ablation",
            "baseline_arm_id": baseline_arm_id,
            "baseline_budget": float(baseline_budget),
            "alpha": float(alpha),
            "correction": "Holm-Bonferroni",
            "decisions": decisions,
        }
        self._gate_history.append(report)
        return report

    def evaluate_removal_ablation(
        self,
        arm_id: str,
        full_scores_by_family: Mapping[str, float],
        ablated_scores_by_family: Mapping[str, float],
        *,
        full_budget: float = 1.0,
        ablated_budget: float = 1.0,
        alpha: float = 0.05,
        min_contribution: float = 0.0,
        max_family_regression_on_keep: float = 0.02,
        bootstrap_repetitions: int = 2000,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Matched-budget removal/ablation gate: retains arm ONLY if its removal significantly degrades performance."""
        batch = self.evaluate_batch_removal_ablation(
            {arm_id: (full_scores_by_family, ablated_scores_by_family)},
            full_budgets={arm_id: full_budget},
            ablated_budgets={arm_id: ablated_budget},
            alpha=alpha,
            min_contribution=min_contribution,
            max_family_regression_on_keep=max_family_regression_on_keep,
            bootstrap_repetitions=bootstrap_repetitions,
            seed=seed,
        )
        return {"gate_type": "removal_ablation", **batch["decisions"][arm_id]}

    def evaluate_batch_removal_ablation(
        self,
        comparisons: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]],
        *,
        full_budgets: Mapping[str, float] | None = None,
        ablated_budgets: Mapping[str, float] | None = None,
        alpha: float = 0.05,
        min_contribution: float = 0.0,
        max_family_regression_on_keep: float = 0.02,
        bootstrap_repetitions: int = 2000,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not comparisons:
            raise ValueError("comparisons must be non-empty")
        require_finite_float(alpha, "alpha", min_value=1e-4, max_value=0.25)
        require_finite_float(min_contribution, "min_contribution")
        require_finite_float(max_family_regression_on_keep, "max_family_regression_on_keep", min_value=0.0)

        raw_p: dict[str, float] = {}
        stats_by_arm: dict[str, dict[str, Any]] = {}
        protected: set[str] = set()
        for arm_id, (full_sc, abl_sc) in comparisons.items():
            if arm_id not in self._arms:
                raise KeyError(f"Unknown solver arm: {arm_id!r}")
            arm = self._arms[arm_id]
            fb = float(full_budgets[arm_id]) if full_budgets and arm_id in full_budgets else arm.matched_budget_units
            ab = float(ablated_budgets[arm_id]) if ablated_budgets and arm_id in ablated_budgets else arm.matched_budget_units
            self._validate_matched_budget(fb, ab, label=f"removal:{arm_id}")
            if arm.is_baseline:
                protected.add(arm_id)
                continue
            fams, diffs = self._aligned_diffs(full_sc, abl_sc)
            ci_low, ci_high = bootstrap_mean_ci(diffs, repetitions=bootstrap_repetitions, seed=seed, confidence=0.95)
            test = paired_sign_flip(diffs, alternative="greater", seed=seed)
            raw_p[arm_id] = float(test["p_value"])
            stats_by_arm[arm_id] = {
                "n_families": len(fams),
                "mean_contribution": round(sum(diffs) / len(diffs), 6),
                "min_family_contribution": round(min(diffs), 6),
                "_raw_ci_low": float(ci_low),
                "_raw_min_diff": float(min(diffs)),
                "bootstrap_ci_95": [round(ci_low, 6), round(ci_high, 6)],
                "p_value": round(float(test["p_value"]), 6),
                "test_method": test["method"],
            }

        holm = add_rejections(holm_bonferroni(raw_p), alpha=alpha) if raw_p else {}
        decisions: dict[str, Any] = {}
        for arm_id in sorted(comparisons.keys()):
            arm = self._arms[arm_id]
            if arm_id in protected:
                decisions[arm_id] = {
                    "arm_id": arm_id,
                    "retained": True,
                    "action": "PROTECTED_BASELINE",
                    "status": arm.status,
                    "reason": "non_deletable_baseline_arm",
                }
                continue
            st = stats_by_arm[arm_id]
            h = holm[arm_id]
            ci_low = float(st.pop("_raw_ci_low"))
            min_diff = float(st.pop("_raw_min_diff"))
            holm_reject = bool(h["reject"])
            retained = bool(holm_reject and ci_low > min_contribution and min_diff >= -max_family_regression_on_keep - 1e-12)
            self._arms[arm_id] = SolverArm(
                arm_id=arm.arm_id,
                domain=arm.domain,
                solver_kind=arm.solver_kind,
                is_baseline=False,
                status="RETAINED" if retained else "REMOVED",
                matched_budget_units=arm.matched_budget_units,
                metadata=arm.metadata,
            )
            decisions[arm_id] = {
                "arm_id": arm_id,
                **st,
                "p_adjusted": round(float(h["p_adjusted"]), 6),
                "holm_reject": holm_reject,
                "retained": retained,
                "action": "RETAIN" if retained else "REMOVE",
                "status": self._arms[arm_id].status,
            }

        report = {
            "gate_type": "batch_removal_ablation",
            "alpha": float(alpha),
            "correction": "Holm-Bonferroni",
            "decisions": decisions,
        }
        self._gate_history.append(report)
        return report

    def solve_domain(
        self,
        domain: str,
        context: Mapping[str, Any],
        *,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        require_non_empty_str(domain, "domain")
        if not isinstance(context, Mapping):
            raise ContractValidationError("context must be a mapping")
        active = self.list_arms(domain=domain, active_only=True)
        outputs: list[dict[str, Any]] = []
        for arm in active:
            solver = self._solvers.get(arm.arm_id)
            if solver is None:
                continue
            if hasattr(solver, "step"):
                res = solver.step(context, seed=seed)
            elif hasattr(solver, "propose_open_ended"):
                res = solver.propose_open_ended(context, seed=seed)
            elif hasattr(solver, "wake_sleep_cycle"):
                res = solver.wake_sleep_cycle(
                    str(context.get("target_task_fp", "default_fp")),
                    context,
                    context.get("trajectories", ()),
                    seed=seed,
                )
            elif hasattr(solver, "evolve_policy"):
                res = solver.evolve_policy(context.get("experience_records", ()))
            elif hasattr(solver, "adapt"):
                res = solver.adapt(
                    context.get("task_observations", ()),
                    max_steps=int(context.get("max_steps", 4)),
                )
            elif callable(solver):
                res = solver(context, seed=seed)
            else:
                continue
            outputs.append(
                {
                    "arm_id": arm.arm_id,
                    "domain": domain,
                    "result": res,
                    "advisory_only": True,
                    "can_certify": False,
                    "can_promote": False,
                }
            )
        return outputs


__all__ = [
    "CANONICAL_PORTFOLIO_DOMAINS",
    "MultiDomainAlgorithmPortfolio",
    "PROTECTED_BASELINE_ARM_IDS",
    "SolverArm",
    "_default_damped_newton_solver",
    "_default_projected_subgrad_solver",
]
