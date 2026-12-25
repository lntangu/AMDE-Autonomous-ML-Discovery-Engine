"""Tests for V8 Slice 4.3 (Research Intelligence) and Slice 4.4 (Controlled Self-Evolution)."""

from __future__ import annotations

from pathlib import Path

import pytest

from amde_v75.core import SecurityBoundaryError
from amde_v8.evolution import ControlledSelfEvolution, is_protected_path
from amde_v8.research_intelligence import ControlledResearchCoordinator

AGKTI_PKG = Path(__file__).resolve().parents[1] / "vendor" / "agkti_eng_pkg_v1.1.0"


def test_slice43_research_coordinator_end_to_end(tmp_path: Path) -> None:
    coord = ControlledResearchCoordinator(tmp_path / "rc_ws", agkti_package_dir=AGKTI_PKG)
    rep = coord.run_research_cycle(run_id="s43-test", budget_ms=120.0, n_seeds=6)
    assert rep["world_model_consistent"] is True
    assert rep["quality_metrics"]["reproducibility_ok"] is True
    assert rep["quality_metrics"]["voi_calibration_status"] == "UNCALIBRATED"
    assert rep["quality_metrics"]["contradictions_discovered"] >= 1
    assert rep["status"] in ("VERIFIED", "REFUTED")


def test_slice44_controlled_evolution_blocks_protected_and_unverified(tmp_path: Path) -> None:
    evo = ControlledSelfEvolution(tmp_path / "evo_ws")
    assert is_protected_path("src/amde_v75/sandbox.py") is True
    assert is_protected_path("src/amde_v8/voi.py") is False

    p_prot, sha = evo.propose(
        proposal_id="evo-001",
        bottleneck_summary="Tighten POSIX pipe cleanup",
        improvement_hypothesis="Adding non-blocking drain avoids hang",
        target_paths=["src/amde_v75/sandbox.py"],
        baseline_metric={"hang_risk": 1},
        candidate_metric={"hang_risk": 0},
        rollback_plan="git revert <commit>",
        independent_verification_passed=True,
    )
    assert len(sha) == 64
    assert p_prot.touches_protected_boundary is True
    assert p_prot.approval_status == "PENDING_HUMAN_APPROVAL"
    with pytest.raises(SecurityBoundaryError, match="human approval"):
        evo.check_apply_allowed(p_prot, human_approved=False)
    evo.check_apply_allowed(p_prot, human_approved=True)

    p_unv, _ = evo.propose(
        proposal_id="evo-002",
        bottleneck_summary="Tune VOI penalty",
        improvement_hypothesis="Lower penalty improves recall",
        target_paths=["src/amde_v8/voi.py"],
        baseline_metric={"regret": 0.1},
        candidate_metric={"regret": 0.05},
        rollback_plan="revert voi.py",
        independent_verification_passed=False,
    )
    with pytest.raises(SecurityBoundaryError, match="independent verification"):
        evo.check_apply_allowed(p_unv, human_approved=True)

    p_reg, _ = evo.propose(
        proposal_id="evo-003",
        bottleneck_summary="Regressing change",
        improvement_hypothesis="None",
        target_paths=["src/amde_v8/voi.py"],
        baseline_metric={"regret": 0.1},
        candidate_metric={"regret": 0.5},
        rollback_plan="revert",
        independent_verification_passed=True,
        regression_detected=True,
    )
    assert p_reg.approval_status == "REJECTED"
    with pytest.raises(SecurityBoundaryError, match="rejected"):
        evo.check_apply_allowed(p_reg, human_approved=True)
