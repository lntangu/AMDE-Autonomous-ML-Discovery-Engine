"""Priority 2 regression tests for CalibratedPredictor (binary, multiclass, imbalance, leakage, serialization)."""

from __future__ import annotations

import json
import math

import pytest

from amde_v75.core import ValidationError
from amde_v8.calibration import CalibratedPredictor


def test_calibrated_predictor_binary_platt_and_json_roundtrip() -> None:
    # Deliberately overconfident binary probabilities -> Platt should improve/preserve reliability.
    cal_probs = [[0.99, 0.01], [0.95, 0.05], [0.7, 0.3], [0.6, 0.4], [0.4, 0.6], [0.3, 0.7], [0.05, 0.95], [0.01, 0.99], [0.8, 0.2], [0.2, 0.8]]
    cal_y = [0, 0, 1, 0, 1, 0, 1, 1, 0, 1]
    cp = CalibratedPredictor(method="platt", brier_tolerance=0.05, ece_tolerance=0.1).fit_from_calibration_split(
        cal_probs, cal_y, source_estimator="unit_binary"
    )
    out = cp.calibrate([[0.9, 0.1], [0.1, 0.9]])
    assert len(out) == 2 and all(abs(sum(r) - 1.0) < 1e-9 for r in out)
    # Deterministic JSON round-trip (zero pickle)
    restored = CalibratedPredictor.from_dict(json.loads(cp.to_json()))
    assert restored.calibrate([[0.9, 0.1], [0.1, 0.9]]) == out
    assert restored.metadata["fit_strategy"] == "dedicated_calibration_split"


def test_calibrated_predictor_multiclass_temperature_and_imbalance() -> None:
    probs = (
        [[0.92, 0.05, 0.03]] * 6
        + [[0.08, 0.84, 0.08]] * 2
        + [[0.05, 0.10, 0.85]] * 2
        + [[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]]
    )
    y = [0] * 6 + [1] * 2 + [2] * 2 + [0, 1]
    cp = CalibratedPredictor(method="auto", brier_tolerance=0.02, ece_tolerance=0.05).fit_from_calibration_split(probs, y)
    assert cp.metadata["resolved_method"] == "temperature"
    out = cp.calibrate([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]])
    assert all(abs(sum(r) - 1.0) < 1e-9 for r in out)
    with pytest.raises(ValidationError, match="binary classification only"):
        CalibratedPredictor(method="platt").fit_from_calibration_split(probs, y)


def test_calibrated_predictor_validation_and_rejection_gate() -> None:
    cp = CalibratedPredictor(method="platt", min_samples=8)
    with pytest.raises(ValidationError, match="non-empty"):
        cp.fit_from_calibration_split([], [])
    with pytest.raises(ValidationError, match="Non-finite"):
        cp.fit_from_calibration_split([[float("nan"), 0.5]] * 8, [0, 1] * 4)
    with pytest.raises(ValidationError, match="deviates from 1.0"):
        cp.fit_from_calibration_split([[0.8, 0.8]] * 8, [0, 1] * 4)
    with pytest.raises(ValidationError, match="Need >= 8"):
        cp.fit_from_calibration_split([[0.9, 0.1], [0.1, 0.9]], [0, 1])
    with pytest.raises(ValidationError, match="at least 2 classes"):
        cp.fit_from_calibration_split([[0.9, 0.1]] * 8, [0] * 8)

    # Already-perfect eval probs -> tightening tolerance=0 rejects any worsening.
    cal_p = [[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8], [0.1, 0.9]]
    cal_y = [0, 1, 0, 1, 0, 1, 0, 1]
    ev_p = [[0.99, 0.01]] * 4 + [[0.01, 0.99]] * 4
    ev_y = [0] * 4 + [1] * 4
    rej = CalibratedPredictor(method="platt", brier_tolerance=0.0, ece_tolerance=0.0).fit_from_calibration_split(
        cal_p, cal_y, eval_probs=ev_p, eval_y=ev_y
    )
    assert rej.calibration_applied is False
    assert rej.reject_reason in ("REJECTED_WORSENED_BRIER", "REJECTED_WORSENED_ECE")
    # Rejected predictor returns untouched validated probabilities!
    assert math.isclose(rej.calibrate([[0.99, 0.01]])[0][0], 0.99, rel_tol=1e-6)


def test_calibrated_predictor_oof_sklearn_compatibility() -> None:
    from sklearn.datasets import load_breast_cancer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    # Strict train/test split: test NEVER touches fit_oof!
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    base_factory = lambda sd: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=sd))  # noqa: E731
    cp = CalibratedPredictor(method="platt", brier_tolerance=0.02, ece_tolerance=0.05).fit_oof(
        Xtr.tolist(), ytr.tolist(), base_factory, n_folds=3, seed=42, source_estimator="sklearn_logreg"
    )
    final_est = base_factory(42).fit(Xtr, ytr)
    raw_te = final_est.predict_proba(Xte).tolist()
    cal_te = cp.calibrate(raw_te)
    assert len(cal_te) == len(yte)
    assert cp.metadata["fit_strategy"] == "stratified_oof_3fold"
    assert cp.metadata["n_cal_samples"] == len(ytr)
    assert all(abs(sum(r) - 1.0) < 1e-9 for r in cal_te)
