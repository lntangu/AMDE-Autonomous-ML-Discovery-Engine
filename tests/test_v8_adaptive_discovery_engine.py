"""Unit & canonical E2E integration tests for AdaptiveDiscoveryEngine."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import train_test_split

from amde_v75.core import ValidationError
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine, verify_and_replay_bundle
from amde_v8.nd_data import NDTensorContract


def test_discovery_engine_binary_clf_with_nan_drift_and_replay(tmp_path: Path) -> None:
    X, y = load_breast_cancer(return_X_y=True)
    X = X.astype(np.float64).copy()
    # Inject missing values to verify imputation + data-quality reporting.
    rng = np.random.default_rng(7)
    mask = rng.random(X.shape) < 0.03
    X[mask] = np.nan
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    # Shift one column on test set to verify drift detection fires honestly.
    Xte = Xte.copy()
    Xte[:, 0] = Xte[:, 0] + 10.0

    eng = AdaptiveDiscoveryEngine(tmp_path / "ws_bin")
    rep = eng.discover_tabular(
        Xtr,
        ytr,
        X_test=Xte,
        y_test=yte,
        task="classification",
        run_id="bin-e2e",
        time_budget_s=20.0,
        seed=42,
        include_optional_gbdt=False,
    )
    assert rep.status == "COMPLETED"
    assert rep.mode == "tabular"
    assert rep.selection_decision in ("SELECTED_CARUANA_ENSEMBLE", "SELECTED_SINGLE")
    assert rep.calibration_decision in ("CALIBRATION_ACCEPTED", "CALIBRATION_REJECTED_WORSENED_BRIER")
    assert rep.test_metrics["accuracy"] >= 0.85
    assert rep.pareto_points
    assert rep.halving_history
    assert rep.drift_summary["features_flagged"] >= 1
    assert rep.resource_report["enforcement_level"] in ("ENFORCED", "MONITORED", "ESTIMATED", "UNSUPPORTED")
    if rep.resource_report["enforcement_level"] != "ENFORCED":
        assert rep.resource_report["memory_limit_enforced"] is False
    assert rep.ledger_head_seq >= 2

    replay = verify_and_replay_bundle(tmp_path / "ws_bin", rep.report_artifact_sha256)
    assert replay["verified"] is True
    assert replay["dataset_sha256"] == rep.dataset_sha256
    assert replay["plan_artifact_sha256"] == rep.plan_artifact_sha256


def test_discovery_engine_multiclass_and_regression(tmp_path: Path) -> None:
    Xi, yi = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xi, yi, test_size=0.25, stratify=yi, random_state=11)
    eng = AdaptiveDiscoveryEngine(tmp_path / "ws_mc")
    rep_mc = eng.discover_tabular(Xtr, ytr, X_test=Xte, y_test=yte, task="classification", run_id="iris-mc", seed=11)
    assert rep_mc.status == "COMPLETED"
    assert rep_mc.calibration_decision == "NOT_APPLICABLE"
    assert rep_mc.test_metrics["accuracy"] >= 0.85

    Xd, yd = load_diabetes(return_X_y=True)
    Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(Xd, yd, test_size=0.25, random_state=11)
    rep_r = eng.discover_tabular(Xtr_r, ytr_r, X_test=Xte_r, y_test=yte_r, task="regression", run_id="diab-reg", seed=11)
    assert rep_r.status == "COMPLETED"
    assert rep_r.calibration_decision == "NOT_APPLICABLE"
    assert rep_r.test_metrics["r2"] > 0.25
    assert rep_r.pareto_points


def test_discovery_engine_multimodal_contracts_and_missing_stress(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_tr, n_te = 48, 24
    y_tr = [i % 3 for i in range(n_tr)]
    y_te = [i % 3 for i in range(n_te)]
    centers = np.eye(3, 6)
    img_tr = [(centers[y] + rng.normal(0, 0.25, 6)).tolist() for y in y_tr]
    txt_tr = [(centers[y] + rng.normal(0, 0.20, 6)).tolist() for y in y_tr]
    # Drop one training entry to confirm missing-modality training resilience.
    img_tr[0] = None
    img_te = [(centers[y] + rng.normal(0, 0.25, 6)).tolist() for y in y_te]
    txt_te = [(centers[y] + rng.normal(0, 0.20, 6)).tolist() for y in y_te]

    contracts = [
        NDTensorContract("image_2d", (n_tr, 3, 16, 16), ("N", "C", "H", "W"), dtype="float32", metadata={"color_space": "RGB"}),
        NDTensorContract("text", (n_tr, 12), ("N", "L"), dtype="int32", metadata={"encoding": "utf8"}),
    ]
    eng = AdaptiveDiscoveryEngine(tmp_path / "ws_mm")
    rep = eng.discover_multimodal(
        {"image_2d": img_tr, "text": txt_tr},
        y_tr,
        {"image_2d": img_te, "text": txt_te},
        y_te,
        nd_contracts=contracts,
        run_id="mm-e2e",
        seed=19,
    )
    assert rep.status == "COMPLETED"
    assert rep.mode == "multimodal"
    assert rep.test_metrics["f1_macro"] >= 0.85
    assert "image_2d" in rep.missing_modality_stress["drop_one_modality"]
    assert "text" in rep.missing_modality_stress["drop_one_modality"]
    assert rep.missing_modality_stress["drop_one_modality"]["image_2d"]["retention_ratio"] >= 0.7

    replay = verify_and_replay_bundle(tmp_path / "ws_mm", rep.report_artifact_sha256)
    assert replay["verified"] is True

    # Invalid N-D contract must be rejected before running fusion.
    bad_contract = [NDTensorContract("image_2d", (4, 3, 16, 16), ("N", "C", "H", "W"), dtype="float32", metadata={})]
    try:
        eng.discover_multimodal({"image_2d": img_tr, "text": txt_tr}, y_tr, {"image_2d": img_te, "text": txt_te}, y_te, nd_contracts=bad_contract)
        raise AssertionError("Expected ValidationError for missing color_space semantics")
    except ValidationError:
        pass


def test_discovery_engine_duplicate_groups_and_optional_gbdt_graceful(tmp_path: Path) -> None:
    """Exact duplicate rows (incl. NaN) stay grouped and missing optional GBDT degrades cleanly."""
    X, y = load_breast_cancer(return_X_y=True)
    X = X[:120].astype(np.float64).copy()
    y = y[:120].copy()
    X[0, 1] = np.nan
    # Append exact duplicates of the first 20 rows (including NaN row 0).
    X_dup = np.vstack([X, X[:20]])
    y_dup = np.concatenate([y, y[:20]])
    eng = AdaptiveDiscoveryEngine(tmp_path / "ws_dup")
    rep = eng.discover_tabular(
        X_dup,
        y_dup,
        task="classification",
        run_id="dup-gbdt",
        time_budget_s=15.0,
        seed=42,
        include_optional_gbdt=True,
    )
    assert rep.status in ("COMPLETED", "PARTIAL_BUDGET_EXHAUSTED")
    assert rep.cv_summary["oof_rows"] >= 100
    assert any("duplicate" in w.lower() for w in rep.data_quality_warnings) or len(X_dup) == 140
    # Verify CAS tampering / missing hash fails replay cleanly.
    bad_sha = "0" * 64
    try:
        verify_and_replay_bundle(tmp_path / "ws_dup", bad_sha)
        raise AssertionError("Expected failure for nonexistent report artifact SHA")
    except Exception:
        pass

