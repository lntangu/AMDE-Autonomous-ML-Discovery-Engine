"""Tests for AMDE V8 Slice 3 — Scientific Discovery Engine (falsifiability, planning, replay, stats, negative results)."""

from __future__ import annotations

from pathlib import Path

import pytest

from amde_v75.core import ValidationError
from amde_v75.ledger import WalEventLedger
from amde_v8.knowledge_atlas import KnowledgeAtlas
from amde_v8.scientific import Hypothesis, ScientificDiscoveryEngine

AGKTI_PKG = Path(__file__).resolve().parents[1] / "vendor" / "agkti_eng_pkg_v1.1.0"


def test_hypothesis_requires_falsifiable_prediction() -> None:
    bad = Hypothesis(
        hypothesis_id="HYP-BAD-001",
        statement="Non-falsifiable claim",
        supporting_evidence=[],
        contradicting_evidence=[],
        assumptions=[],
        confidence="LOW",
        falsifiable_prediction="",
        proposed_experiments=[{"experiment_id": "E1", "candidate_name": "sgd_base", "baseline_name": "sgd_base"}],
        success_criteria={"min_paired_ci_lo": 0.0},
        failure_criteria={"paired_ci_lo_lte": 0.0},
    )
    with pytest.raises(ValidationError, match="falsifiable_prediction"):
        bad.validate()


def test_v8_slice3_end_to_end_verifies_norm_mom_rms_and_refutes_universal_hybrid(tmp_path: Path) -> None:
    pkg = AGKTI_PKG if (AGKTI_PKG / "manifest.json").is_file() else None
    eng = ScientificDiscoveryEngine(tmp_path / "sci_ws", agkti_package_dir=pkg)
    rep = eng.run_pipeline(run_id="s3-test-01", n_seeds=10, seed_start=2000)

    by_hyp = {o["plan"]["hypothesis_id"]: o["verification"] for o in rep["outcomes"]}
    assert by_hyp["HYP-OPT-001"]["replay_ok"] is True
    assert by_hyp["HYP-OPT-001"]["verdict"] == "REFUTED"
    assert by_hyp["HYP-OPT-001"]["per_landscape_win_rates"]["heldout_shifted_quad"] < 0.80

    assert by_hyp["HYP-OPT-002"]["replay_ok"] is True
    assert by_hyp["HYP-OPT-002"]["verdict"] == "VERIFIED"
    assert by_hyp["HYP-OPT-002"]["paired_delta_ci95"][0] > 0.0
    assert by_hyp["HYP-OPT-002"]["cand_min_log10"] >= by_hyp["HYP-OPT-002"]["base_min_log10"]

    with KnowledgeAtlas(tmp_path / "sci_ws" / "knowledge_atlas.sqlite3") as atlas:
        h1 = atlas.get_node("hyp:HYP-OPT-001")
        h2 = atlas.get_node("hyp:HYP-OPT-002")
        assert h1 is not None and h1["status"] == "REFUTED"
        assert h2 is not None and h2["status"] == "VERIFIED"

    with WalEventLedger(tmp_path / "sci_ws" / "ledger.sqlite3") as led:
        ok, cnt, msg = led.verify_chain_streaming()
        assert ok and cnt == rep["ledger_head_seq"] and msg == "OK"

    assert (tmp_path / "sci_ws" / "scientific_report.md").is_file()
    assert (tmp_path / "sci_ws" / "scientific_report.json").is_file()


def test_v8_slice3_reproducible_repeat(tmp_path: Path) -> None:
    r1 = ScientificDiscoveryEngine(tmp_path / "r1").run_pipeline(run_id="rep-1", n_seeds=6, seed_start=3000)
    r2 = ScientificDiscoveryEngine(tmp_path / "r2").run_pipeline(run_id="rep-2", n_seeds=6, seed_start=3000)
    v1 = {o["plan"]["hypothesis_id"]: (o["verification"]["verdict"], o["verification"]["paired_mean_delta"], o["verification"]["paired_delta_ci95"]) for o in r1["outcomes"]}
    v2 = {o["plan"]["hypothesis_id"]: (o["verification"]["verdict"], o["verification"]["paired_mean_delta"], o["verification"]["paired_delta_ci95"]) for o in r2["outcomes"]}
    assert v1 == v2
