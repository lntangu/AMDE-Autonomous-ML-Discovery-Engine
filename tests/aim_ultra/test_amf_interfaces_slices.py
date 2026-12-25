"""Tests for AMF (registry, benchmark, optimization, portfolio, lifecycle), future interfaces, and both vertical slices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amde.aim_ultra.amf import (
    LicensePolicy,
    ModelCard,
    ModelHealthStatus,
    ModelLifecycleController,
    ModelPortfolio,
    ModelRegistry,
    OptimizationExperimentConfig,
    OptimizationLab,
    OptimizationMethod,
    RoutingConstraints,
    build_default_amde_benchmark_suite,
    evaluate_interaction_risks,
)
from amde.aim_ultra.amf.optimization import prune_weights_numpy, quantize_weights_numpy
from amde.aim_ultra.contracts import (
    AuthorityRole,
    DataLeakageError,
    DseChangeType,
    DseClassificationError,
    EvidencePointer,
    LicenseViolationError,
    LifecycleTransitionError,
    ModelLifecycleState,
    ModelProvenanceKind,
    ModelRegressionError,
    ProvenanceError,
    sha256_bytes,
)
from amde.aim_ultra.interfaces import (
    ControlledSelfEvolutionController,
    DseChangeProposal,
    NoOpStrategicAdapter,
    SelfEvolutionProposal,
    compute_vcfe_confusion_matrix,
    default_research_tracks,
    validate_dse_change,
)
from amde.aim_ultra.workflows import _make_fixture_predictor, run_amf_vertical_slice, run_discovery_vertical_slice
from amde.research.hypotheses import HypothesisRegistry


def test_amf_registry_license_separation_and_acquisition() -> None:
    reg = ModelRegistry(license_policy=LicensePolicy())
    good = ModelCard(
        model_id="m_good",
        family="f1",
        architecture="tx",
        version="1.0",
        source_provider="local",
        artifact_ref="local://m_good",
        license_id="apache-2.0",
        permitted_usage=("research", "evaluation"),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL,
        weight_sha256="a" * 64,
        estimated_ram_mib=512.0,
    )
    bad = ModelCard(
        model_id="m_bad",
        family="f2",
        architecture="tx",
        version="1.0",
        source_provider="remote",
        artifact_ref="https://example.invalid/m_bad",
        license_id="cc-by-nc-4.0",
        permitted_usage=("evaluation",),
        provenance_kind=ModelProvenanceKind.REAL_MODEL_REMOTE,
        weight_sha256=None,
    )
    reg.discover(good)
    reg.discover(bad)
    # Discovery did NOT auto-acquire weights!
    assert reg.acquisition_record("m_good") is None
    assert reg.check_eligibility("m_good").eligible is True
    rep_bad = reg.check_eligibility("m_bad")
    assert rep_bad.eligible is False
    assert not rep_bad.license_ok and not rep_bad.provenance_ok and not rep_bad.cost_ok
    with pytest.raises(LicenseViolationError):
        reg.record_weight_acquisition("m_bad", authorized=True, verified_weight_sha256="b" * 64)
    with pytest.raises(ProvenanceError):
        reg.record_weight_acquisition("m_good", authorized=True, verified_weight_sha256="c" * 64)
    acq = reg.record_weight_acquisition("m_good", authorized=True, verified_weight_sha256="a" * 64, mode="local_verified")
    assert acq.acquired is True


def test_amf_benchmark_all_7_categories_and_optimization_lab() -> None:
    suite = build_default_amde_benchmark_suite()
    cats = {t.category for t in suite.tasks}
    assert len(cats) == 7
    base_rep = suite.evaluate("base", _make_fixture_predictor(accuracy_mode="baseline"))
    parent_rep = suite.evaluate("parent", _make_fixture_predictor(accuracy_mode="parent"))
    assert parent_rep.is_fixture_simulated is True
    assert parent_rep.overall_accuracy > base_rep.overall_accuracy
    assert parent_rep.invalid_output_rate < base_rep.invalid_output_rate
    assert parent_rep.brier_score is not None and parent_rep.ece_calibration is not None
    assert parent_rep.subjective_mean_separate is not None  # Kept separate from auto accuracy!

    # Real deterministic NumPy weight transforms across precisions & pruning modes
    w = np.random.default_rng(3).normal(0.0, 0.3, size=(32, 32)).astype(np.float32)
    for fmt in ("fp32", "fp16", "bf16", "int8", "int4"):
        _, wm = quantize_weights_numpy(w, fmt)
        assert len(wm.child_weight_sha256) == 64
        if fmt == "fp32":
            assert wm.max_abs_error == 0.0
    _, pm_s = prune_weights_numpy(w, 0.5, "structured")
    _, pm_u = prune_weights_numpy(w, 0.5, "unstructured")
    assert pm_s.sparsity_fraction >= 0.45 and pm_u.sparsity_fraction >= 0.45

    # Interaction order risk checks
    risks = evaluate_interaction_risks([OptimizationMethod.QUANTIZATION, OptimizationMethod.FINE_TUNING, OptimizationMethod.PRUNING])
    assert any("quantization_before_fine_tuning" in r for r in risks)

    # Multi-teacher distillation requires >= 2 parents
    with pytest.raises(ProvenanceError):
        OptimizationExperimentConfig(
            "d1", OptimizationMethod.DISTILLATION, "multi_teacher", ("only_one",), "student"
        )

    # Regression check blocks severe degradation vs parent
    lab = OptimizationLab()
    cfg = OptimizationExperimentConfig(
        "opt_reg", OptimizationMethod.QUANTIZATION, "int4", ("parent",), "child_bad", max_allowed_accuracy_drop=0.05
    )
    child_bad_rep = suite.evaluate("child_bad", _make_fixture_predictor(accuracy_mode="baseline"))
    with pytest.raises(ModelRegressionError):
        lab.compare_and_record(cfg, parent_report=parent_rep, baseline_report=base_rep, child_report=child_bad_rep, raise_on_regression=True)


def test_amf_lifecycle_fsm_and_portfolio_routing() -> None:
    reg = ModelRegistry()
    card_a = ModelCard("a", "f", "arch", "1.0", "loc", "loc://a", "mit", ("research", "evaluation"), ModelProvenanceKind.REAL_MODEL_LOCAL, weight_sha256="a" * 64, estimated_ram_mib=128.0)
    card_b = ModelCard("b", "f", "arch", "1.1", "loc", "loc://b", "mit", ("research", "evaluation"), ModelProvenanceKind.REAL_MODEL_LOCAL, weight_sha256="b" * 64, estimated_ram_mib=128.0)
    reg.discover(card_a)
    reg.discover(card_b)
    lc = ModelLifecycleController(reg)
    lc.register_discovered("a")
    # Illegal shortcut DISCOVERED -> ACTIVE rejected!
    with pytest.raises(LifecycleTransitionError):
        lc.transition("a", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="skip")

    suite = build_default_amde_benchmark_suite()
    rep_a = suite.evaluate("a", _make_fixture_predictor(accuracy_mode="parent"), provenance_kind=ModelProvenanceKind.REAL_MODEL_LOCAL)
    ptr = EvidencePointer("1" * 64, "bench", "ev_a")
    lc.transition("a", ModelLifecycleState.ELIGIBLE, role=AuthorityRole.PROMOTION_GATE, reason="ok")
    lc.transition("a", ModelLifecycleState.EVALUATED, role=AuthorityRole.VERIFIER, reason="ok", benchmark_report=rep_a)
    lc.transition("a", ModelLifecycleState.CANDIDATE, role=AuthorityRole.VERIFIER, reason="ok")
    # Leakage blocks qualification!
    with pytest.raises(DataLeakageError):
        lc.transition("a", ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="leak", benchmark_report=rep_a, evidence_pointer=ptr, benchmark_leakage_detected=True)
    # Missing evidence blocks qualification!
    with pytest.raises(ProvenanceError):
        lc.transition("a", ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="no_ev", benchmark_report=rep_a, evidence_pointer=None)
    lc.transition("a", ModelLifecycleState.QUALIFIED, role=AuthorityRole.PROMOTION_GATE, reason="ok", benchmark_report=rep_a, evidence_pointer=ptr)
    lc.transition("a", ModelLifecycleState.ACTIVE, role=AuthorityRole.PROMOTION_GATE, reason="go", evidence_pointer=ptr, slot="s1")

    # Portfolio uncertainty + health fallback + route rollback
    pf = ModelPortfolio(reg)
    pf.register_route("typed_algir_proposal", ["b", "a"], expected_latency_ms={"b": 10.0, "a": 5.0})
    assert pf.route("typed_algir_proposal").selected_model_id == "b"
    assert pf.route("typed_algir_proposal", primary_uncertainty=0.9).selected_model_id == "a"
    assert pf.route("typed_algir_proposal", constraints=RoutingConstraints(max_latency_ms=6.0)).selected_model_id == "a"
    pf.set_health("b", ModelHealthStatus.UNHEALTHY)
    d = pf.route("typed_algir_proposal")
    assert d.selected_model_id == "a" and d.used_fallback is True
    pf.register_route("typed_algir_proposal", ["a"])
    assert pf.rollback_route("typed_algir_proposal") == ["b", "a"]


def test_future_research_interfaces_dse_vcfe_and_self_evolution(tmp_path: Path) -> None:
    cm = compute_vcfe_confusion_matrix(
        ["search_policy", "representation", "operator_expressivity", "resource_budget"],
        ["search_policy", "representation", "search_policy", "resource_budget"],
    )
    assert cm["accuracy"] == 0.75 and cm["false_remedy_rate"] == 0.25

    # DSE Type 1/2 CANNOT claim new expressive power!
    p_bad = DseChangeProposal("d1", DseChangeType.TYPE_1_MACRO, "cached macro", True, "a" * 64, "b" * 64)
    with pytest.raises(DseClassificationError):
        validate_dse_change(p_bad)
    p_ok1 = DseChangeProposal("d2", DseChangeType.TYPE_2_COMPRESSIVE_ABSTRACTION, "library", False, "a" * 64, "b" * 64)
    assert validate_dse_change(p_ok1)["expressive_power_expanded"] is False
    # Type 3 requires VCFE certificate + independent verification ref
    p_t3_missing = DseChangeProposal("d3", DseChangeType.TYPE_3_NEW_SEMANTICS, "new op", True, "a" * 64, "b" * 64)
    with pytest.raises(DseClassificationError):
        validate_dse_change(p_t3_missing)
    p_t3_ok = DseChangeProposal("d4", DseChangeType.TYPE_3_NEW_SEMANTICS, "new op", True, "a" * 64, "b" * 64, "vcfe_1", EvidencePointer("c" * 64, "ver", "ok"))
    assert validate_dse_change(p_t3_ok)["expressive_power_expanded"] is True

    # Tracks & NoOp strategic adapter
    assert len(default_research_tracks()) == 5
    noop = NoOpStrategicAdapter().propose({}, allowed_roles=["PROPOSER"])
    assert noop["consensus_is_proof"] is False and noop["cost_usd"] == 0.0

    # Controlled Self-Evolution enforces registered hypothesis, no source edits, stale hash, and rollback
    hreg = HypothesisRegistry(tmp_path / "hypotheses.sqlite")
    hreg.register(
        {
            "hypothesis_id": "H_EVO_1",
            "claim": "Raising mutation rate improves held-out target-reaching rate under matched compute.",
            "mechanism": "Higher mutation diversity escapes deceptive local basins across unseen families.",
            "population": "Synthetic and unseen optimization task generator families outside discovery set.",
            "intervention": {"mut_rate": 0.2},
            "comparator": {"mut_rate": 0.1},
            "outcome": "Mean held-out target-reaching rate across independent generator families.",
            "direction": "greater",
            "minimum_effect": 0.05,
            "alpha": 0.05,
            "benchmark_families": ["fam_a", "fam_b", "fam_c", "fam_d", "fam_e", "fam_f"],
            "seeds": [11, 22, 33],
            "expected_sd": 0.04,
            "target_power": 0.80,
            "exclusion_criteria": ["Exclude only corrupted inputs verified prior to outcome inspection."],
            "analysis_plan": "Paired family-level sign-flip test with Holm-Bonferroni correction and cluster bootstrap CI.",
        }
    )
    evo = ControlledSelfEvolutionController({"mut_rate": 0.1}, hypothesis_registry=hreg, require_registered_hypothesis=True)
    h0 = evo.current_config_hash
    assert not evo.evaluate_proposal(SelfEvolutionProposal("p1", "H_EVO_1", h0, {"mut_rate": 0.2}, True, True, 0.1, 0.02, 0.01, "snap"), role=AuthorityRole.PROMOTION_GATE).accepted
    assert not evo.evaluate_proposal(SelfEvolutionProposal("p2", "UNREG", h0, {"mut_rate": 0.2}, False, True, 0.1, 0.02, 0.01, "snap"), role=AuthorityRole.PROMOTION_GATE).accepted
    assert not evo.evaluate_proposal(SelfEvolutionProposal("p3", "H_EVO_1", "0" * 64, {"mut_rate": 0.2}, False, True, 0.1, 0.02, 0.01, "snap"), role=AuthorityRole.PROMOTION_GATE).accepted
    assert evo.evaluate_proposal(SelfEvolutionProposal("p4", "H_EVO_1", h0, {"mut_rate": 0.2}, False, True, 0.1, 0.02, 0.01, "snap"), role=AuthorityRole.PROMOTION_GATE).accepted
    assert evo.current_config["mut_rate"] == 0.2
    assert evo.rollback()["mut_rate"] == 0.1


def test_end_to_end_discovery_vertical_slice(tmp_path: Path) -> None:
    res = run_discovery_vertical_slice(tmp_path / "discovery_slice")
    assert res["passed"] is True, res
    assert res["replay"]["outcome"] == "VERIFIED_MATCH"
    assert res["final_loss"] < res["initial_loss"]
    assert res["ledger_chain"]["valid"] is True
    assert res["artifact_store_ok"] is True
    assert res["memory_ingest"]["status"] == "INGESTED"


def test_end_to_end_amf_vertical_slice(tmp_path: Path) -> None:
    res = run_amf_vertical_slice(tmp_path / "amf_slice")
    assert res["passed"] is True, res
    assert res["is_fixture_simulated"] is True
    assert res["denied_eligibility"]["eligible"] is False
    assert res["route_normal"]["selected_model_id"] == "fixture-child-int8"
    assert res["route_fallback"]["selected_model_id"] == "fixture-parent-fp32"
    assert res["rolled_back_to"] == "fixture-parent-fp32"
    assert res["ledger_chain"]["valid"] is True
    assert res["artifact_store_ok"] is True
