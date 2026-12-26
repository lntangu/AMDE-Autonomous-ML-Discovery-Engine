"""CLI UX, user-CSV discover, bundle replay, and actionable error handling tests (P0/P7)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from sklearn.datasets import load_diabetes, load_iris

from amde_v8.cli import main as cli_main
from amde_v8.kaggle_readiness import COMPETITION_TASK_SUPPORT


def _capture(capsys, argv: list[str]) -> tuple[int, dict]:
    rc = cli_main(argv)
    out = capsys.readouterr().out
    return rc, json.loads(out)


def test_cli_discover_csv_clf_reg_and_bundle_replay(tmp_path: Path, capsys) -> None:
    # 1. Classification CSV end-to-end
    Xi, yi = load_iris(return_X_y=True)
    X0, X1 = Xi[yi == 0][:25], Xi[yi == 1][:25]
    clf_csv = tmp_path / "iris_bin.csv"
    with clf_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["f0", "f1", "f2", "f3", "label"])
        for r0, r1 in zip(X0, X1, strict=True):
            w.writerow([*r0.tolist(), 0])
            w.writerow([*r1.tolist(), 1])

    ws_clf = tmp_path / "ws_clf"
    rc, rep = _capture(capsys, ["discover", "--csv", str(clf_csv), "--target", "label", "--task", "classification", "--out", str(ws_clf), "--budget", "2"])
    assert rc == 0 and rep["status"] == "VERIFIED"
    assert rep["verification_receipt"]["verdict"] == "VERIFIED"
    assert "--bundle" in rep["next_replay_cmd"]

    # Bundle replay via CLI MUST verify CAS plan, report, WAL, AND VerificationReceipt!
    rc_rp, rp = _capture(capsys, ["replay", "--ws", str(ws_clf), "--bundle", rep["report_artifact_sha256"]])
    assert rc_rp == 0 and rp["verified"] is True
    assert rp["receipt_check"]["present"] is True and rp["receipt_check"]["valid"] is True

    # 2. Regression CSV with adaptive engine
    Xd, yd = load_diabetes(return_X_y=True)
    reg_csv = tmp_path / "diab.csv"
    with reg_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(Xd.shape[1])] + ["y"])
        for row, tgt in zip(Xd[:60], yd[:60], strict=True):
            w.writerow([round(float(v), 6) for v in row] + [round(float(tgt), 4)])

    ws_reg = tmp_path / "ws_reg"
    rc_r, rep_r = _capture(capsys, ["discover", "--csv", str(reg_csv), "--target", "y", "--task", "regression", "--engine", "adaptive", "--out", str(ws_reg)])
    assert rc_r == 0 and rep_r["verification_status"] == "VERIFIED"
    rc_rr, rpr = _capture(capsys, ["replay", "--ws", str(ws_reg), "--bundle", rep_r["report_artifact_sha256"]])
    assert rc_rr == 0 and rpr["verified"] is True and rpr["receipt_check"]["valid"] is True


def test_cli_error_ux_no_tracebacks_and_nonexistent_replay_fails_closed(tmp_path: Path, capsys) -> None:
    # Bad JSON returns structured error JSON + exit 2 (no uncaught traceback)
    rc1, e1 = _capture(capsys, ["modality", "validate", "--spec", "{bad"])
    assert rc1 == 2 and e1["error"] == "ValidationError" and "hint" in e1

    # Missing required VOI fields returns structured TypeError JSON + exit 2
    rc2, e2 = _capture(capsys, ["voi", "score", "--candidates", "[{}]"])
    assert rc2 == 2 and e2["error"] == "TypeError" and "hint" in e2

    # Nonexistent workspace MUST fail closed (never silently create an empty ghost DB!)
    ghost = tmp_path / "does_not_exist_ws"
    rc3, e3 = _capture(capsys, ["replay", "--ws", str(ghost)])
    assert rc3 == 2 and e3["error"] == "FileNotFoundError" and not ghost.exists()

    # Empty dir without ledger/world_model DB MUST fail closed
    empty_ws = tmp_path / "empty_ws"
    empty_ws.mkdir()
    rc4, e4 = _capture(capsys, ["replay", "--ws", str(empty_ws)])
    assert rc4 == 2 and e4["error"] == "FileNotFoundError"

    # Bad CSV missing target / non-numeric feature
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("a,b\n1,oops\n2,3\n", encoding="utf-8")
    rc5, e5 = _capture(capsys, ["discover", "--csv", str(bad_csv), "--target", "missing_col", "--task", "classification", "--out", str(tmp_path / "o1")])
    assert rc5 == 2 and e5["error"] == "ValidationError"
    rc6, e6 = _capture(capsys, ["discover", "--csv", str(bad_csv), "--target", "a", "--task", "classification", "--out", str(tmp_path / "o2")])
    assert rc6 == 2 and e6["error"] == "ValidationError"


def test_cli_doctor_info_agkti_benchmark_audit_and_kaggle_labels(tmp_path: Path, capsys) -> None:
    rc_d, doc = _capture(capsys, ["doctor", "--agkti", str(tmp_path / "no_agkti")])
    assert rc_d == 0 and doc["agkti_package_verified"] is False and "agkti" in doc["notes"]

    rc_i, info = _capture(capsys, ["info", "--agkti", str(tmp_path / "no_agkti")])
    assert rc_i == 0 and info["agkti_pin"] is None and info["agkti_note"] is not None

    rc_b, ba = _capture(capsys, ["benchmark-audit"])
    assert rc_b == 0 and "aim_benchmarks" in ba and "phase_k_reports" in ba
    assert "aim_six_workload_benchmark_v3.json" in ba["aim_benchmarks"]

    assert COMPETITION_TASK_SUPPORT["time_series_forecasting"] == "VALIDATED_CPU_BASELINE_NEURAL_DEFERRED"
    assert COMPETITION_TASK_SUPPORT["audio_video_3d_4d"] == "CONTRACT_ONLY_NEURAL_DEFERRED"
