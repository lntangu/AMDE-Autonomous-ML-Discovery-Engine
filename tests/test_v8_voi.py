"""Tests for V8 Slice 4.2 — Value of Information Engine, Calibration, Drift & Policy Benchmarks."""

from __future__ import annotations

from amde_v8.voi import (
    ExperimentCandidateVOI,
    ValueOfInformationEngine,
    assess_calibration,
    compute_brier_score,
    compute_ece,
    evaluate_voi_policies,
)


def test_voi_calibration_honesty_and_drift_detection() -> None:
    # Fewer than 10 samples -> MUST report UNCALIBRATED
    unc = assess_calibration([0.8, 0.2, 0.9], [1, 0, 1])
    assert unc["calibration_status"] == "UNCALIBRATED" and unc["brier_score"] is None

    probs = [0.9, 0.8, 0.85, 0.1, 0.2, 0.15, 0.7, 0.3, 0.95, 0.05]
    outcomes = [1, 1, 1, 0, 0, 0, 1, 0, 1, 0]
    cal = assess_calibration(probs, outcomes, baseline_brier=0.02)
    assert cal["calibration_status"] == "CALIBRATED"
    assert compute_brier_score(probs, outcomes) < 0.05
    assert compute_ece(probs, outcomes) < 0.20

    drifted = assess_calibration([0.9] * 10, [0] * 10, baseline_brier=0.05, drift_threshold=0.05)
    assert drifted["calibration_status"] == "DRIFT_DETECTED" and drifted["drift_detected"] is True


def test_voi_selection_stopping_and_policy_comparison() -> None:
    cands = [
        ExperimentCandidateVOI("cheap_high_gain", "H1", "prov:1", 0.6, False, 0.9, 1.0, 20.0),
        ExperimentCandidateVOI("slow_low_gain", "H2", "prov:2", 0.95, False, 0.1, 0.5, 100.0),
        ExperimentCandidateVOI("uncertain_mid", "H3", "prov:3", 0.5, False, 0.4, 0.8, 40.0),
    ]
    voi = ValueOfInformationEngine(cost_penalty_per_ms=0.001, max_threads=2)
    pick = voi.select_next(cands, remaining_budget_ms=50.0, min_expected_utility=0.0)
    assert pick["selected"] == "cheap_high_gain"
    assert pick["best_score"]["calibration_status"] == "UNCALIBRATED"

    stop_budget = voi.select_next(cands, remaining_budget_ms=5.0)
    assert stop_budget["selected"] is None and stop_budget["stopping_reason"] == "budget_or_thread_exhausted"

    stop_util = voi.select_next(cands, remaining_budget_ms=200.0, min_expected_utility=99.0)
    assert stop_util["selected"] is None and stop_util["stopping_reason"] == "expected_utility_below_stopping_threshold"

    comp = evaluate_voi_policies(
        cands,
        {"cheap_high_gain": 0.9, "slow_low_gain": 0.05, "uncertain_mid": 0.2},
        budget_ms=60.0,
        seed=7,
    )
    assert comp["policies"]["voi_utility_per_cost"]["best_single_regret"] == 0.0
    assert comp["policies"]["no_additional_experiment"]["total_cost_ms"] == 0.0
