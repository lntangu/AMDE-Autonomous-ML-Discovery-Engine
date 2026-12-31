"""Comprehensive tests for AMDE V8.0.0rc1 three-profile release modules & CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from amde_v75.classic import build_synthetic_classification_fixture
from amde_v75.core import ValidationError
from amde_v8.cli import main as v8_main
from amde_v8.failure_frontier import FailureFrontierStore, FrontierEntry, seed_default_v8_frontier
from amde_v8.kaggle_readiness import validate_submission_file, write_validated_submission_csv
from amde_v8.nd_data import NDTensorContract, StreamingMeanVariance, iter_bounded_chunks
from amde_v8.pipeline import DiscoveryPipeline
from amde_v8.profiles import inspect_profile


def _cli(args: list[str], capsys) -> tuple[int, object]:
    rc = v8_main(args)
    return rc, json.loads(capsys.readouterr().out.strip())


def test_three_profiles_importable_and_classic_isolated() -> None:
    c = inspect_profile("classic")
    a = inspect_profile("aim")
    f = inspect_profile("full")
    assert c["all_core_modules_importable"] and c["isolation_check"]["classic_independent_of_aim_llm_gpu"] is True
    assert a["all_core_modules_importable"] and a["spec"]["requires_aim"] is True
    assert f["all_core_modules_importable"] and not f["spec"]["requires_llm"] and not f["spec"]["requires_gpu"]


def test_nd_tensor_contracts_separate_rank_from_semantics_and_stream_resume() -> None:
    vid = NDTensorContract("video", (16, 64, 64, 3), ("T", "H", "W", "C"), metadata={"fps": 24, "color_space": "sRGB"})
    vol = NDTensorContract("spatiotemporal_4d", (10, 8, 16, 16), ("T", "D", "H", "W"), units="kelvin", coordinate_frame="grid", time_semantics="seconds")
    assert vid.validate()["rank"] == 4 and vol.validate()["rank"] == 4
    with pytest.raises(ValidationError):
        NDTensorContract("spatiotemporal_4d", (10, 8, 16, 16), ("T", "H", "W", "C"), units="kelvin").validate()
    with pytest.raises(ValidationError):
        NDTensorContract("tabular", (10, 3), ("N", "F"), aliasing="borrowed_readonly", mutable=True, metadata={"feature_names": ["a", "b", "c"]}).validate()

    data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    r1 = StreamingMeanVariance()
    chunks = list(iter_bounded_chunks(data, chunk_size=2))
    r1.update_chunk(*chunks[0])
    ck = r1.checkpoint()
    r2 = StreamingMeanVariance.from_checkpoint(ck)
    for off, ch in chunks[1:]:
        r2.update_chunk(off, ch)
    fin = r2.finalize()
    assert fin["count"] == 6 and abs(fin["mean"] - 3.5) < 1e-12 and abs(fin["variance"] - 3.5) < 1e-12


def test_failure_frontier_detects_cycles_and_allows_new_conditions(tmp_path: Path) -> None:
    st = FailureFrontierStore(tmp_path / "ff.json")
    for e in seed_default_v8_frontier():
        st.add(e)
    same = st.check_repeat_risk("VOI probability calibration across independent classification datasets Brier ECE")
    assert same["cycle_risk_detected"] is True
    changed = st.check_repeat_risk(
        "Quasi-Newton L-BFGS-B outperforming adaptive first-order norm_mom_rms under noisy mini-batch gradients",
        conditions_tag="variance_reduced_svrg",
    )
    assert changed["reconsideration_allowed"] is True and changed["cycle_risk_detected"] is False
    st.add(FrontierEntry("FF-NEW", "test", "distinct item", "NOT_YET_TESTED", "na", "na", "ev:1", "run"))
    assert FailureFrontierStore(tmp_path / "ff.json").summarize()["total_entries"] == 6


def test_kaggle_submission_writer_and_validator(tmp_path: Path) -> None:
    out = tmp_path / "sub.csv"
    res = write_validated_submission_csv(out, id_col="id", ids=["a", "b", "c"], pred_col="target", preds=[0.1, 0.5, 0.9], min_value=0.0, max_value=1.0)
    assert res["valid"] is True and res["rows"] == 3
    bad = tmp_path / "bad.csv"
    bad.write_text("id,target\na,nan\na,1.5\n", encoding="utf-8")
    chk = validate_submission_file(bad, expected_id_col="id", expected_pred_cols=["target"], expected_rows=3, max_value=1.0)
    assert chk["valid"] is False and chk["error_count"] >= 3


def test_shadow_mode_router_integrated_in_discovery_pipeline(tmp_path: Path) -> None:
    X, y, cols = build_synthetic_classification_fixture(n_samples=90, seed=42)
    rep = DiscoveryPipeline(tmp_path / "s1").run(X, y, cols, run_id="shadow-test", budget=2)
    assert rep.status == "VERIFIED"
    assert rep.shadow_route_summary is not None
    assert rep.shadow_route_summary["mode"] == "SHADOW_ONLY_NO_BEHAVIOR_CHANGE"


def test_new_rc1_cli_commands_end_to_end(tmp_path: Path, capsys) -> None:
    from amde_v8 import __version__ as v8_version

    rc, doc = _cli(["doctor"], capsys)
    assert rc == 0 and doc["version"] == v8_version and all(doc["profiles_importable"].values())

    rc, prof = _cli(["profile", "inspect", "--name", "classic"], capsys)
    assert rc == 0 and prof["isolation_check"]["classic_independent_of_aim_llm_gpu"] is True

    rc, mods = _cli(["modality", "list"], capsys)
    assert rc == 0 and len(mods) == 10

    rc, mv = _cli(["modality", "validate", "--spec", json.dumps({"modality": "video", "shape": [4, 16, 16, 3], "axis_roles": ["T", "H", "W", "C"], "metadata": {"fps": 24, "color_space": "RGB"}})], capsys)
    assert rc == 0 and mv["valid"] is True

    rc, pl = _cli(["plan", "--task", "classification", "--budget", "3", "--dry-run"], capsys)
    assert rc == 0 and pl["executed"] is False and len(pl["candidates"]) == 3

    rc, ex = _cli(["explain", "--topic", "secs"], capsys)
    assert rc == 0 and "SECS" in ex["explanation"]

    rc, rt = _cli(["route", "--minibatch", "--dim", "12", "--samples", "200"], capsys)
    assert rc == 0 and rt["regime"] == "REGIME_D_UNCERTAIN"

    rc, ff = _cli(["failure-frontier", "list"], capsys)
    assert rc == 0 and ff["summary"]["total_entries"] == 5

    rc, kg = _cli(["kaggle", "checklist"], capsys)
    assert rc == 0 and kg["task_support"]["tabular_classification"] == "READY_CLASSIC_CPU"

    ev_dir = Path(__file__).resolve().parents[1] / "evidence"
    rc, ba = _cli(["benchmark-audit", "--evidence-dir", str(ev_dir)], capsys)
    assert rc == 0 and ba["matrices_found"] == 4
