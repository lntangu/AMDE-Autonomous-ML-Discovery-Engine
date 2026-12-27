"""Unit, leakage, conformal-interval & canonical V7.5 E2E tests for Time-Series Domain Pack."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import pytest

from amde_v75.core import ValidationError
from amde_v75.data import ArtifactRegistry
from amde_v75.ledger import WalEventLedger
from amde_v8.time_series_pack import (
    TemporalTaskContract,
    TimeSeriesDiscoveryWorkflow,
    causal_impute_series,
    conformal_quantile,
    detect_causal_anomalies,
    forecast_drift,
    forecast_exog_lag_ridge,
    online_conformal_calibrate,
    pinball_loss,
)


def test_time_series_pack_lazy_imports() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.time_series_pack; "
            "print(any(m in sys.modules for m in ('numpy','scipy','sklearn','torch')))",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "False"


def test_causal_imputation_and_future_poison_anomaly_proof() -> None:
    clean, n_imp = causal_impute_series([10.0, float("nan"), 12.0, float("inf"), 15.0], policy="ffill_causal")
    assert clean == [10.0, 10.0, 12.0, 12.0, 15.0] and n_imp == 2
    with pytest.raises(ValidationError):
        causal_impute_series([float("nan"), 1.0, 2.0], policy="ffill_causal")
    with pytest.raises(ValidationError):
        causal_impute_series([1.0, float("nan"), 2.0], policy="reject")

    # Future-poison test: mutating series[25:] by +1e6 must NOT alter flags/scores[:25]!
    base = [math.sin(i * 0.4) + 0.05 * i for i in range(40)]
    base[20] = 18.0  # clear spike
    poisoned = list(base)
    for j in range(25, len(poisoned)):
        poisoned[j] += 1e6
    r1 = detect_causal_anomalies(base, window=10, z_threshold=3.5)
    r2 = detect_causal_anomalies(poisoned, window=10, z_threshold=3.5)
    assert 20 in r1["anomaly_indices"]
    assert r1["flags"][:25] == r2["flags"][:25]
    assert r1["scores"][:25] == r2["scores"][:25]


def test_conformal_quantile_pinball_drift_and_exog() -> None:
    assert conformal_quantile([1.0, 2.0, 3.0, 4.0, 5.0], alpha=0.2) == 5.0
    assert math.isclose(pinball_loss([10.0], [8.0], 0.9), 1.8, abs_tol=1e-9)
    assert math.isclose(pinball_loss([10.0], [12.0], 0.9), 0.2, abs_tol=1e-9)
    assert [round(v, 4) for v in forecast_drift([1.0, 2.0, 3.0, 4.0], 2)] == [5.0, 6.0]
    ex_tr = [[math.sin(i * 0.3)] for i in range(30)]
    y_tr = [2.0 * ex_tr[i - 1][0] + 1.0 if i > 0 else 1.0 for i in range(30)]
    ex_fu = [[math.sin((30 + h) * 0.3)] for h in range(3)]
    preds = forecast_exog_lag_ridge(y_tr, ex_tr, ex_fu, 3, lags=2)
    assert len(preds) == 3 and all(math.isfinite(p) for p in preds)


def test_time_series_workflow_canonical_embargo_conformal_and_anomalies(tmp_path: Path) -> None:
    # Deterministic seasonal + trend synthetic signal with 2 injected spikes.
    series = [10.0 + 0.15 * t + 3.0 * math.sin(2.0 * math.pi * t / 7.0) for t in range(96)]
    labels = [0] * 96
    series[60] += 18.0
    labels[60] = 1
    series[82] -= 18.0
    labels[82] = 1
    series[30] = float("nan")  # causal forward-fill tested end-to-end
    exog = [[math.sin(2.0 * math.pi * t / 7.0)] for t in range(96)]

    contract = TemporalTaskContract(
        target_name="load",
        horizon=4,
        context_window=20,
        frequency="daily",
        season=7,
        gap=2,
        alpha=0.10,
        missing_policy="ffill_causal",
        exogenous_names=("sin_season",),
        time_unit="day",
    )
    ws = tmp_path / "ts_ws"
    rep = TimeSeriesDiscoveryWorkflow(ws).run(
        series,
        contract,
        exogenous=exog,
        anomaly_labels=labels,
        enable_tree_lag=True,
        run_id="ts-e2e",
    )
    assert rep.status == "COMPLETED"
    assert rep.verification_status == "VERIFIED"
    assert rep.verification_receipt is not None and rep.verification_receipt["verdict"] == "VERIFIED"
    assert rep.imputed_count == 1
    assert rep.conformal_intervals["gap_embargo"] == 2
    assert 0.0 <= rep.conformal_intervals["empirical_coverage"] <= 1.0
    assert len(rep.conformal_intervals["q_by_horizon"]) == 4
    assert rep.anomaly_summary["metrics"]["recall"] >= 0.5
    assert "exog_lag_ridge" in rep.model_metrics
    assert ArtifactRegistry(ws / "cas").get_bytes(rep.report_artifact_sha256)
    with WalEventLedger(ws / "ledger.sqlite3") as ledger:
        ok, head, _ = ledger.verify_chain_streaming()
        assert ok is True and head >= 1


def test_online_conformal_zero_future_leakage_and_missing_feedback() -> None:
    # Future-poisoning proof: changing outcomes at indices >= 15 must NOT alter intervals[:15].
    origins = list(range(20, 60, 2))
    preds = [[10.0, 10.5] for _ in origins]
    trues_a = [[10.0 + (0.4 if i < 10 else 6.0), 10.5 + (0.5 if i < 10 else 6.5)] for i in range(len(origins))]
    trues_b = [list(r) for r in trues_a]
    for i in range(15, len(trues_b)):
        trues_b[i] = [1e6, -1e6]
    # Inject a missing outcome in the past (shared by both) to prove skipping without crash.
    trues_a[4] = [None, float("nan")]
    trues_b[4] = [None, float("nan")]

    cal = [[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]]
    for policy in ("split_conformal", "rolling_conformal", "aci", "aci_scaled"):
        ra = online_conformal_calibrate(cal, origins, preds, trues_a, horizon=2, gap=1, alpha=0.10, policy=policy, gamma=0.05, rolling_window=10, feedback_delay=2, return_trace=True)
        rb = online_conformal_calibrate(cal, origins, preds, trues_b, horizon=2, gap=1, alpha=0.10, policy=policy, gamma=0.05, rolling_window=10, feedback_delay=2, return_trace=True)
        assert ra["skipped_missing_feedback"] >= 1
        # Steps 0..14 (first 30 trace entries for horizon=2) must be bit-for-bit identical on predictions/intervals!
        for k in range(30):
            sa, sb = ra["trace"][k], rb["trace"][k]
            assert (sa["lower"], sa["upper"], sa["q_used"], sa["alpha_t"], sa["scale_used"]) == (
                sb["lower"],
                sb["upper"],
                sb["q_used"],
                sb["alpha_t"],
                sb["scale_used"],
            )


def test_aci_improves_coverage_under_abrupt_shift_and_replay_deterministic() -> None:
    cal = [[0.2 + 0.05 * i for i in range(20)]]
    origins = list(range(100))
    preds = [[0.0] for _ in origins]
    # Stationary for first 20 origins, then abrupt 5x residual regime shift.
    trues = [[0.5 if i % 2 == 0 else -0.5] if i < 20 else [3.0 if i % 2 == 0 else -3.0] for i in origins]

    r_split = online_conformal_calibrate(cal, origins, preds, trues, horizon=1, gap=0, alpha=0.10, policy="split_conformal", rolling_window=20)
    r_aci = online_conformal_calibrate(cal, origins, preds, trues, horizon=1, gap=0, alpha=0.10, policy="aci", gamma=0.05, rolling_window=20)
    r_scaled = online_conformal_calibrate(cal, origins, preds, trues, horizon=1, gap=0, alpha=0.10, policy="aci_scaled", gamma=0.05, rolling_window=20)
    r_scaled_2 = online_conformal_calibrate(cal, origins, preds, trues, horizon=1, gap=0, alpha=0.10, policy="aci_scaled", gamma=0.05, rolling_window=20)

    assert r_split["empirical_coverage"] < 0.30
    assert r_aci["empirical_coverage"] > r_split["empirical_coverage"] + 0.40
    assert r_scaled["empirical_coverage"] > r_split["empirical_coverage"] + 0.40
    assert r_scaled["replay_trace_sha256"] == r_scaled_2["replay_trace_sha256"]
    assert len(r_scaled["window_coverages"]) == 4
    assert r_scaled["feedback_updates_applied"] > 0


def test_workflow_accepts_aci_scaled_policy(tmp_path: Path) -> None:
    series = [5.0 + (0.5 * math.sin(i * 0.5) if i < 50 else 4.0 * math.sin(i * 0.5)) for i in range(110)]
    contract = TemporalTaskContract(target_name="y", horizon=2, context_window=20, season=7, gap=1, alpha=0.10)
    rep = TimeSeriesDiscoveryWorkflow(tmp_path / "aci_ws").run(
        series,
        contract,
        enable_tree_lag=False,
        calibration_policy="aci_scaled",
        aci_gamma=0.05,
        rolling_window=20,
        feedback_delay=1,
        run_id="ts-aci-e2e",
    )
    assert rep.conformal_intervals["policy"] == "aci_scaled"
    assert rep.conformal_intervals["feedback_delay"] == 1
    assert rep.conformal_intervals["replay_trace_sha256"]
