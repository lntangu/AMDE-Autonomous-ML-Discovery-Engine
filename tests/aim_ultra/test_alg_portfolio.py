"""M4 Black-Box Acceptance & Adversarial Tests for ALG-002 MultiDomainAlgorithmPortfolio."""

from __future__ import annotations

import pytest

from amde.aim_ultra import alg_portfolio, portfolio_tracks
from amde.aim_ultra.alg_portfolio import (
    CANONICAL_PORTFOLIO_DOMAINS,
    MultiDomainAlgorithmPortfolio,
    PROTECTED_BASELINE_ARM_IDS,
    SolverArm,
)
from amde.aim_ultra.contracts import ExperimentProtocolError


def _family_scores(vals: list[float]) -> dict[str, float]:
    return {f"fam_{i}": v for i, v in enumerate(vals)}


def test_canonical_import_identity_and_all_4_domains() -> None:
    assert alg_portfolio.MultiDomainAlgorithmPortfolio is portfolio_tracks.MultiDomainAlgorithmPortfolio
    assert alg_portfolio.SolverArm is portfolio_tracks.SolverArm

    pf = MultiDomainAlgorithmPortfolio()
    assert pf.advisory_only is True
    assert pf.can_certify is False
    assert pf.can_promote is False
    assert set(CANONICAL_PORTFOLIO_DOMAINS).issubset(set(pf.domains()))
    assert CANONICAL_PORTFOLIO_DOMAINS == (
        "optimizer_ir",
        "search_policy",
        "numerical_solver",
        "constraint_solver",
    )
    for dom in CANONICAL_PORTFOLIO_DOMAINS:
        arms = pf.list_arms(domain=dom, active_only=True)
        assert len(arms) >= 1
        assert any(a.is_baseline for a in arms)


def test_protected_baselines_non_deletable_and_overwrite_blocked() -> None:
    pf = MultiDomainAlgorithmPortfolio()
    for base_id in sorted(PROTECTED_BASELINE_ARM_IDS):
        with pytest.raises(ExperimentProtocolError):
            pf.remove_arm(base_id)
        base_arm = pf.get_arm(base_id)
        assert base_arm is not None and base_arm.is_baseline is True
        with pytest.raises(ExperimentProtocolError):
            pf.register_arm(
                SolverArm(base_id, base_arm.domain, "override", is_baseline=True),
                overwrite=True,
            )
        with pytest.raises(ExperimentProtocolError):
            pf.register_arm(
                SolverArm(base_id, base_arm.domain, "override", is_baseline=False),
                overwrite=True,
            )

    # Non-baseline arm can be registered and removed cleanly
    custom = SolverArm("custom_opt", "optimizer_ir", "heuristic", is_baseline=False)
    pf.register_arm(custom)
    removed = pf.remove_arm("custom_opt")
    assert removed.status == "REMOVED"


def test_entry_ablation_matched_budget_holm_bonferroni_and_guards() -> None:
    pf = MultiDomainAlgorithmPortfolio()
    pf.register_arm(SolverArm("cand_strong", "optimizer_ir", "algir", matched_budget_units=1.0))
    pf.register_arm(SolverArm("cand_regress", "optimizer_ir", "algir", matched_budget_units=1.0))
    pf.register_arm(SolverArm("cand_noisy", "optimizer_ir", "algir", matched_budget_units=1.0))
    pf.register_arm(SolverArm("cand_overbudget", "optimizer_ir", "algir", matched_budget_units=2.0))

    base = _family_scores([0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50])
    strong = _family_scores([0.70, 0.72, 0.68, 0.74, 0.69, 0.71, 0.73, 0.70])
    regress = _family_scores([0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.40])  # -0.10 drop > 0.02 guard
    noisy = _family_scores([0.51, 0.49, 0.50, 0.52, 0.48, 0.50, 0.51, 0.49])

    # Unmatched budget rejected fail-closed!
    with pytest.raises(ExperimentProtocolError, match="Unmatched compute budget"):
        pf.evaluate_entry_ablation(
            {"cand_overbudget": strong},
            base,
            baseline_arm_id="baseline_sgd",
            baseline_budget=1.0,
        )

    # Family mismatch & <2 families rejected!
    with pytest.raises(ExperimentProtocolError):
        pf.evaluate_entry_ablation({"cand_strong": {"fam_0": 0.7}}, {"fam_0": 0.5}, baseline_arm_id="baseline_sgd")
    with pytest.raises(ExperimentProtocolError):
        pf.evaluate_entry_ablation({"cand_strong": {"fam_0": 0.7, "fam_x": 0.7}}, base, baseline_arm_id="baseline_sgd")

    report = pf.evaluate_entry_ablation(
        {"cand_strong": strong, "cand_regress": regress, "cand_noisy": noisy},
        base,
        baseline_arm_id="baseline_sgd",
        baseline_budget=1.0,
        alpha=0.05,
        max_family_regression=0.02,
        bootstrap_repetitions=1000,
        seed=42,
    )
    assert report["correction"] == "Holm-Bonferroni"
    decs = report["decisions"]
    assert decs["cand_strong"]["promoted"] is True
    assert decs["cand_strong"]["status"] == "PROMOTED"
    assert decs["cand_strong"]["holm_reject"] is True

    assert decs["cand_regress"]["promoted"] is False
    assert decs["cand_regress"]["status"] == "REJECTED"
    assert decs["cand_regress"]["reason"] == "regression_guard_failed"

    assert decs["cand_noisy"]["promoted"] is False
    assert decs["cand_noisy"]["status"] == "REJECTED"
    assert decs["cand_noisy"]["reason"] == "insufficient_statistical_support"


def test_removal_and_batch_removal_ablation_retains_removes_and_protects() -> None:
    pf = MultiDomainAlgorithmPortfolio()
    pf.register_arm(SolverArm("helpful_arm", "search_policy", "policy", status="PROMOTED"))
    pf.register_arm(SolverArm("useless_arm", "search_policy", "policy", status="PROMOTED"))

    full_helpful = _family_scores([0.80, 0.82, 0.79, 0.81, 0.83, 0.80, 0.82, 0.81])
    abl_helpful = _family_scores([0.55, 0.54, 0.56, 0.55, 0.53, 0.54, 0.55, 0.56])

    full_useless = _family_scores([0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60])
    abl_useless = _family_scores([0.61, 0.60, 0.61, 0.60, 0.60, 0.61, 0.60, 0.60])

    # Unmatched removal budget fails closed!
    with pytest.raises(ExperimentProtocolError, match="Unmatched compute budget"):
        pf.evaluate_removal_ablation(
            "helpful_arm",
            full_helpful,
            abl_helpful,
            full_budget=1.0,
            ablated_budget=0.5,
        )

    batch = pf.evaluate_batch_removal_ablation(
        {
            "helpful_arm": (full_helpful, abl_helpful),
            "useless_arm": (full_useless, abl_useless),
            "baseline_random_search": (full_useless, abl_useless),
        },
        alpha=0.05,
        bootstrap_repetitions=1000,
        seed=7,
    )
    decs = batch["decisions"]
    assert decs["helpful_arm"]["retained"] is True
    assert decs["helpful_arm"]["action"] == "RETAIN"
    assert pf.get_arm("helpful_arm").status == "RETAINED"

    assert decs["useless_arm"]["retained"] is False
    assert decs["useless_arm"]["action"] == "REMOVE"
    assert pf.get_arm("useless_arm").status == "REMOVED"

    assert decs["baseline_random_search"]["retained"] is True
    assert decs["baseline_random_search"]["action"] == "PROTECTED_BASELINE"
    assert decs["baseline_random_search"]["reason"] == "non_deletable_baseline_arm"

    # Single-arm removal helper also works cleanly
    single = pf.evaluate_removal_ablation("helpful_arm", full_helpful, abl_helpful, bootstrap_repetitions=1000, seed=7)
    assert single["gate_type"] == "removal_ablation"
    assert single["retained"] is True


def test_solve_domain_all_4_domains_strictly_advisory() -> None:
    pf = MultiDomainAlgorithmPortfolio()
    pf.register_arm(
        SolverArm("promoted_newton_v2", "numerical_solver", "quasi_newton", status="PROMOTED"),
        solver=lambda ctx, *, seed=0: {"step": [-0.1 * float(x) for x in ctx.get("x0", [1.0, 2.0])]},
    )

    contexts = {
        "optimizer_ir": {"dim": 4},
        "search_policy": {"dim": 4},
        "numerical_solver": {"dim": 3, "x0": [1.0, -2.0, 0.5]},
        "constraint_solver": {"dim": 3, "x0": [2.0, -2.0, 0.5], "box_bound": 1.0},
    }
    for domain, ctx in contexts.items():
        outputs = pf.solve_domain(domain, ctx, seed=11)
        assert len(outputs) >= 1
        for out in outputs:
            assert out["domain"] == domain
            assert out["advisory_only"] is True
            assert out["can_certify"] is False
            assert out["can_promote"] is False
    assert any(o["arm_id"] == "promoted_newton_v2" for o in pf.solve_domain("numerical_solver", contexts["numerical_solver"]))


def test_regression_ablation_rejects_bool_scores() -> None:
    pf = MultiDomainAlgorithmPortfolio()
    pf.register_arm(SolverArm("cand_bool", "optimizer_ir", "algir", matched_budget_units=1.0))
    with pytest.raises((ExperimentProtocolError, TypeError)):
        pf.evaluate_entry_ablation(
            {"cand_bool": {"fam_0": True, "fam_1": False}},  # type: ignore[dict-item]
            {"fam_0": 0.5, "fam_1": 0.5},
            baseline_arm_id="baseline_sgd",
        )
