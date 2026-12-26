"""End-to-end tests for productized AMDE V8 CLIs (U3 World Model, U4 VOI, U5 Evolution, U6 workflow, Phase W domains)."""

from __future__ import annotations

import json
from pathlib import Path

from amde_v8.cli import main as v8_main


def _run_cli(args: list[str], capsys) -> tuple[int, object]:
    rc = v8_main(args)
    out = capsys.readouterr().out.strip()
    return rc, json.loads(out)


def test_u6_full_product_cli_workflow_end_to_end(tmp_path: Path, capsys) -> None:
    # 1. info & domain packs
    rc, info = _run_cli(["info"], capsys)
    assert rc == 0 and info["slices"]["slice4_advanced_intelligence"] == "QUALIFIED"
    rc, doms = _run_cli(["domain", "validate"], capsys)
    assert rc == 0 and doms["all_valid"] is True and doms["count"] == 5

    # 2. World Model CLI lifecycle + replay + verify
    wm_ws = tmp_path / "wm"
    rc, _ = _run_cli(["world-model", "create-entity", "--ws", str(wm_ws), "--id", "alg:norm_mom", "--type", "Algorithm", "--provenance", '{"src":"u6"}'], capsys)
    assert rc == 0
    rc, _ = _run_cli(["world-model", "transition", "--ws", str(wm_ws), "--id", "alg:norm_mom", "--to", "ACTIVE", "--provenance", '{"src":"u6"}'], capsys)
    assert rc == 0
    rc, _ = _run_cli(["world-model", "contradict", "--ws", str(wm_ws), "--id", "alg:norm_mom", "--claim", "0/10 quad", "--evidence", "ev:1", "--provenance", '{"src":"u6"}'], capsys)
    assert rc == 0
    rc, ver = _run_cli(["world-model", "verify", "--ws", str(wm_ws)], capsys)
    assert rc == 0 and ver["consistent"] is True
    rc, rep = _run_cli(["world-model", "replay", "--ws", str(wm_ws)], capsys)
    assert rc == 0 and rep["ledger_ok"] is True

    # 3. VOI CLI rank + select + calibrate (honestly UNCALIBRATED)
    cands = json.dumps([
        {"experiment_id": "e1", "hypothesis_id": "H1", "provenance_id": "p1", "prior_p_success": 0.6, "is_calibrated": False, "expected_gain_if_true": 0.8, "decision_impact_weight": 1.0, "estimated_cost_ms": 20.0},
        {"experiment_id": "e2", "hypothesis_id": "H2", "provenance_id": "p2", "prior_p_success": 0.9, "is_calibrated": False, "expected_gain_if_true": 0.1, "decision_impact_weight": 1.0, "estimated_cost_ms": 80.0},
    ])
    rc, sel = _run_cli(["voi", "select", "--candidates", cands, "--budget-ms", "50"], capsys)
    assert rc == 0 and sel["selected"] == "e1" and sel["best_score"]["calibration_status"] == "UNCALIBRATED"
    rc, cal = _run_cli(["voi", "calibrate", "--probs", "[0.8,0.2]", "--outcomes", "[1,0]"], capsys)
    assert rc == 0 and cal["calibration_status"] == "UNCALIBRATED"

    # 4. Evolution CLI propose + fail-closed verify-gate + approve record
    evo_ws = tmp_path / "evo"
    rc, ep = _run_cli(["evolution", "propose", "--ws", str(evo_ws), "--id", "ep1", "--bottleneck", "slow", "--hypothesis", "cache", "--targets", "src/amde_v75/core.py", "--rollback", "git revert", "--verified"], capsys)
    assert rc == 0 and ep["proposal"]["approval_status"] == "PENDING_HUMAN_APPROVAL"
    sha = ep["proposal_sha256"]
    rc, err = _run_cli(["evolution", "verify-gate", "--ws", str(evo_ws), "--sha", sha], capsys)
    assert rc == 2 and err["error"] == "SecurityBoundaryError"
    rc, ok = _run_cli(["evolution", "verify-gate", "--ws", str(evo_ws), "--sha", sha, "--human-approved"], capsys)
    assert rc == 0 and ok["allowed"] is True
    rc, ap = _run_cli(["evolution", "approve", "--ws", str(evo_ws), "--sha", sha, "--note", "reviewed"], capsys)
    assert rc == 0 and ap["recorded"] == "EVOLUTION_APPROVED_RECORD"
