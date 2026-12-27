"""Unit & canonical V7.5 integration tests for Survival & Ranking Domain Packs."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from amde_v75.core import ValidationError
from amde_v75.data import ArtifactRegistry, ExperimentStore
from amde_v75.ledger import WalEventLedger
from amde_v8.ranking import (
    HybridRecommender,
    ItemPopularityRanker,
    PairwiseLogisticRanker,
    PointwiseRidgeRanker,
    RankingDiscoveryWorkflow,
    RegularizedItemResidualRanker,
    average_precision_at_k,
    evaluate_query_groups_detailed,
    ndcg_at_k,
    parse_kamishima_sushi3_order,
    parse_kamishima_sushi_label_ranking,
    reciprocal_rank,
)
from amde_v8.survival import (
    KaplanMeierEstimator,
    RegularizedCoxPH,
    SurvivalDiscoveryWorkflow,
    WeibullAFT,
    build_landmark_cohort,
    harrell_c_index,
    integrated_brier_score_ipcw,
    validate_longitudinal_feature_times,
)


def test_survival_and_ranking_lazy_imports() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.survival, amde_v8.ranking; "
            "print(any(m in sys.modules for m in ('numpy','scipy','sklearn','torch')))",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "False"


def test_kaplan_meier_exact_hand_computed() -> None:
    # Times: 1(ev), 2(cens), 3(ev), 4(ev) -> S(1)=3/4, S(2)=3/4, S(3)=3/4*1/2=3/8, S(4)=0
    km = KaplanMeierEstimator().fit([1, 2, 3, 4], [1, 0, 1, 1])
    probs = km.predict_at([0.5, 1.0, 2.0, 3.0, 4.0])
    assert math.isclose(float(probs[0]), 1.0, abs_tol=1e-9)
    assert math.isclose(float(probs[1]), 0.75, abs_tol=1e-9)
    assert math.isclose(float(probs[2]), 0.75, abs_tol=1e-9)
    assert math.isclose(float(probs[3]), 0.375, abs_tol=1e-9)
    assert math.isclose(float(probs[4]), 0.0, abs_tol=1e-9)


def test_survival_validation_rejects_invalid_times_and_events() -> None:
    X = np.ones((8, 2))
    with pytest.raises(ValidationError):
        RegularizedCoxPH().fit(X, [0.0] + [1.0] * 7, [1] * 8)
    with pytest.raises(ValidationError):
        WeibullAFT().fit(X, [1.0] * 8, [2] + [1] * 7)


def test_survival_workflow_censoring_cohort_and_loco_canonical(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n = 180
    X = rng.normal(0.0, 1.0, size=(n, 4))
    X[3, 1] = np.nan  # verify fold median imputation
    beta = np.array([1.1, -0.8, 0.4, 0.0])
    rate = np.exp(X[:, :3] @ beta[:3])
    # Fill NaN row for true event generation only.
    rate = np.where(np.isfinite(rate), rate, 1.0)
    event_times = rng.exponential(1.0 / np.clip(rate, 0.05, 20.0)) + 0.05
    censor_times = rng.exponential(2.0, size=n) + 0.05
    times = np.minimum(event_times, censor_times)
    events = (event_times <= censor_times).astype(np.int64)
    # Two imbalanced cohorts (abundant registry vs smaller trial)
    cohorts = ["registry"] * 130 + ["trial"] * 50

    cox = RegularizedCoxPH(l2=0.3).fit(X[:120], times[:120], events[:120])
    aft = WeibullAFT(l2=0.3).fit(X[:120], times[:120], events[:120])
    c_cox = harrell_c_index(times[120:], events[120:], cox.predict_risk(X[120:]))
    c_aft = harrell_c_index(times[120:], events[120:], aft.predict_risk(X[120:]))
    assert c_cox >= 0.72
    assert c_aft >= 0.72

    grid = np.linspace(float(np.quantile(times[:120], 0.2)), float(np.quantile(times[:120], 0.8)), 6)
    ibs_rep = integrated_brier_score_ipcw(times[:120], events[:120], times[120:], events[120:], cox.predict_survival(X[120:], grid), grid)
    assert 0.0 <= ibs_rep["ibs"] <= 0.30

    ws = tmp_path / "surv_ws"
    rep = SurvivalDiscoveryWorkflow(ws).run(X, times, events, cohorts=cohorts, run_id="surv-e2e", n_splits=4, l2=0.3, seed=42)
    assert rep.status == "COMPLETED"
    assert rep.verification_status == "VERIFIED"
    assert rep.verification_receipt is not None and rep.verification_receipt["verdict"] == "VERIFIED"
    assert rep.medical_validity_claim is False
    assert rep.cv_metrics[rep.selected_model]["harrell_c_index"] >= 0.72
    assert "registry" in rep.cohort_metrics and "trial" in rep.cohort_metrics
    assert "registry" in rep.loco_ood_metrics and "trial" in rep.loco_ood_metrics
    assert ArtifactRegistry(ws / "cas").get_bytes(rep.report_artifact_sha256)
    with WalEventLedger(ws / "ledger.sqlite3") as ledger:
        ok, head, _ = ledger.verify_chain_streaming()
        assert ok is True and head >= 1
    with ExperimentStore(ws / "experiments.sqlite3") as store:
        assert store is not None


def test_ranking_metrics_closed_form_and_pairwise_workflow(tmp_path: Path) -> None:
    # Closed-form checks
    assert math.isclose(ndcg_at_k([3, 2, 0], [0.9, 0.5, 0.1], k=3), 1.0, abs_tol=1e-9)
    assert math.isclose(reciprocal_rank([0, 0, 1], [0.9, 0.5, 0.1]), 1.0 / 3.0, abs_tol=1e-9)
    assert math.isclose(average_precision_at_k([1, 0, 1], [0.9, 0.5, 0.1], k=3), (1.0 + 2.0 / 3.0) / 2.0, abs_tol=1e-9)

    rng = np.random.default_rng(77)
    w_true = np.array([1.2, -0.9, 0.6, 0.1])
    rows, rels, qids = [], [], []
    for q in range(24):
        Xq = rng.normal(0.0, 1.0, size=(8, 4))
        score_q = Xq @ w_true + rng.normal(0.0, 0.25, size=8)
        ranks = np.argsort(np.argsort(score_q))
        rel_q = np.where(ranks >= 6, 3.0, np.where(ranks >= 4, 1.0, 0.0))
        rows.append(Xq)
        rels.extend(rel_q.tolist())
        qids.extend([f"q{q}"] * 8)
    X_all = np.vstack(rows)

    pw = PairwiseLogisticRanker(l2=0.5, seed=77).fit(X_all[:128], rels[:128], qids[:128])
    pr = PointwiseRidgeRanker(l2=1.0).fit(X_all[:128], rels[:128], qids[:128])
    assert len(pw.predict(X_all[128:], qids[128:])) == 64
    assert len(pr.predict(X_all[128:], qids[128:])) == 64

    ws = tmp_path / "rank_ws"
    rep = RankingDiscoveryWorkflow(ws).run(X_all, rels, qids, k=5, n_splits=4, run_id="rank-e2e", seed=77)
    assert rep.status == "COMPLETED"
    assert rep.verification_status == "VERIFIED"
    assert rep.verification_receipt is not None and rep.verification_receipt["verdict"] == "VERIFIED"
    assert rep.cv_metrics[rep.selected_model]["ndcg@5"] >= 0.80
    assert ArtifactRegistry(ws / "cas").get_bytes(rep.report_artifact_sha256)
    with WalEventLedger(ws / "ledger.sqlite3") as ledger:
        ok, _, _ = ledger.verify_chain_streaming()
        assert ok is True

    # Cold-start hybrid recommender test
    interactions = [("u1", "i1", 5.0), ("u1", "i2", 4.0), ("u2", "i1", 4.5), ("u2", "i3", 2.0), ("u3", "i2", 4.0), ("u3", "i3", 1.5)]
    item_feats = {"i1": [1.0, 0.0], "i2": [0.9, 0.1], "i3": [0.0, 1.0], "i_cold": [1.0, 0.0]}
    rec = HybridRecommender(rank=2).fit(interactions, item_features=item_feats)
    out = rec.predict_pairs([("u1", "i3"), ("u_new", "i_cold")])
    assert out["cold_start_count"] == 1
    assert out["scores"][1] > out["scores"][0]  # cold-start content matches high-rated [1,0] items


def test_canonical_sushi_parsers_and_detailed_query_metrics() -> None:
    cols = ["A1", "A2", "L1", "L2", "L3"]
    rows = [
        [1.0, -1.0, 2, 1, 3],       # valid perm: L2 best (rel=2), L1 (rel=1), L3 (rel=0)
        [0.0, 1.0, 1, 1, 3],        # tie
        [0.0, 0.0, float("nan"), 1, 2],  # missing
        [0.0, 0.0, 1, 9, 2],        # out of range
    ]
    parsed = parse_kamishima_sushi_label_ranking(cols, rows, allow_ties=True)
    assert parsed["n_users_valid"] == 2
    assert parsed["n_rows_with_ties"] == 1
    assert parsed["n_rows_missing_dropped"] == 1
    assert parsed["n_rows_out_of_range_dropped"] == 1
    assert parsed["relevances_matrix"][0] == [1.0, 2.0, 0.0]

    strict_parsed = parse_kamishima_sushi_label_ranking(cols, rows, allow_ties=False)
    assert strict_parsed["n_users_valid"] == 1

    # Reject mislabeled proxy schema lacking L* columns
    with pytest.raises(ValidationError):
        parse_kamishima_sushi_label_ranking(["A1", "A2", "A3"], [[1, 2, 3]])

    order_txt = "10 1\n1 4 2 -1 0 5\n1 3 1 1 2\n"
    po = parse_kamishima_sushi3_order(order_txt)
    assert po["n_users_valid"] == 1
    assert po["n_missing_entries_skipped"] == 1
    assert po["n_invalid_rows_dropped"] == 1
    assert po["orders"][0]["items_and_relevances"] == [(2, 3.0), (0, 1.0), (5, 0.0)]

    pop = ItemPopularityRanker().fit(["i0", "i1", "i0", "i1"], [1.0, 3.0, 1.0, 3.0])
    assert pop.predict(["i1", "i0", "i_unseen"]) == [3.0, 1.0, 2.0]
    det = evaluate_query_groups_detailed(
        ["q1", "q1", "q2", "q2"], [2.0, 0.0, 0.0, 2.0], [1.0, 0.0, 0.0, 1.0],
        k=1, item_ids=["i0", "i1", "i0", "i1"], catalog_size=4,
    )
    assert det["ndcg@1"] == 1.0 and det["catalog_coverage@1"] == 0.5 and len(det["ndcg@1_ci95"]) == 2

    # Prove global normalization + RegularizedItemResidualRanker preserve signed user-item interactions
    # (where query-standardization would erase the sign of a single active user-item feature).
    rng = np.random.default_rng(19)
    rows_x, ys, qids, itids = [], [], [], []
    for u in range(60):
        z = float(rng.choice([-2.0, 2.0]))
        for j in range(4):
            vec = [1.0 if i == j else 0.0 for i in range(4)] + [0.0] * 4
            vec[4 + j] = z
            rows_x.append(vec)
            ys.append((3.0 if j == 0 else 0.0) + (1.5 * z if j == 1 else 0.0))
            qids.append(f"u{u}")
            itids.append(f"i{j}")
    X_s = np.asarray(rows_x, dtype=np.float64)
    rr = RegularizedItemResidualRanker(l2_residual=1.0).fit(X_s[:160, 4:], ys[:160], itids[:160])
    pr_g = PointwiseRidgeRanker(l2=1.0, normalize="global").fit(X_s[:160], ys[:160], qids[:160])
    pr_q = PointwiseRidgeRanker(l2=1.0, normalize="query").fit(X_s[:160], ys[:160], qids[:160])
    pred_rr = rr.predict(X_s[160:, 4:], itids[160:])
    pred_g = pr_g.predict(X_s[160:], qids[160:])
    pred_q = pr_q.predict(X_s[160:], qids[160:])
    assert float(np.corrcoef(pred_rr, ys[160:])[0, 1]) > 0.99
    assert float(np.corrcoef(pred_g, ys[160:])[0, 1]) > 0.99
    assert float(np.corrcoef(pred_g, ys[160:])[0, 1]) > float(np.corrcoef(pred_q, ys[160:])[0, 1]) + 0.05


def test_landmark_survival_strict_cutoff_zero_future_leakage() -> None:
    validate_longitudinal_feature_times([0.0, 50.0, 99.0], landmark_time=99.0, feature_names=["a", "b", "c"])
    with pytest.raises(ValidationError, match="Post-landmark"):
        validate_longitudinal_feature_times([0.0, 100.0], landmark_time=99.0, feature_names=["a", "post"])

    records = [
        {"patient_id": "p1", "time": 10.0, "values": {"biomarker": 2.0}},
        {"patient_id": "p1", "time": 99.0, "values": {"biomarker": 4.5}},
        {"patient_id": "p1", "time": 120.0, "values": {"biomarker": 9999.0}},  # post-cutoff poison!
        {"patient_id": "p2", "time": 50.0, "values": {"biomarker": 1.0}},
        {"patient_id": "p3", "time": 40.0, "values": {"biomarker": 3.0}},
    ]
    # Strict mode rejects post-landmark measurement outright
    with pytest.raises(ValidationError, match="Post-landmark"):
        build_landmark_cohort(
            ["p1", "p2", "p3"], [200.0, 80.0, 150.0], [1, 1, 0], records,
            landmark_time=99.0, feature_keys=["biomarker"], reject_post_landmark_input=True,
        )
    # Causal drop mode excludes p2 (event <= 99), ignores t=120 poison, shifts residual time t-99!
    cohort = build_landmark_cohort(
        ["p1", "p2", "p3"], [200.0, 80.0, 150.0], [1, 1, 0], records,
        landmark_time=99.0, feature_keys=["biomarker"], cohorts=["registry", "registry", "trial"],
        reject_post_landmark_input=False,
    )
    assert cohort["subjects_excluded_at_or_before_landmark"] == 1
    assert cohort["post_landmark_records_dropped"] == 1
    assert cohort["patient_ids"] == ["p1", "p3"]
    assert cohort["residual_times"] == [101.0, 51.0]
    assert cohort["events"] == [1, 0]
    assert cohort["features"] == [[4.5, 2.0], [3.0, 1.0]]
    assert cohort["medical_validity_claim"] is False
    assert cohort["patient_group_unique"] is True


def test_survival_strict_event_validation_and_landmark_edge_cases() -> None:
    bad_events = [0.5, 1.5, -1, 2, float("nan"), float("inf"), float("-inf"), "1", "invalid", True, False, None]
    X8 = np.ones((8, 2))
    for bad in bad_events:
        with pytest.raises(ValidationError):
            KaplanMeierEstimator().fit([1.0, 2.0, 3.0], [1, bad, 0])
        with pytest.raises(ValidationError):
            RegularizedCoxPH().fit(X8, [1.0] * 8, [1, 0, 1, 0, 1, 0, 1, bad])
        with pytest.raises(ValidationError):
            build_landmark_cohort(["p1", "p2"], [120.0, 130.0], [1, bad], [], landmark_time=99.0, feature_keys=["x"])

    # Mismatched lengths & duplicate patient IDs
    with pytest.raises(ValidationError):
        build_landmark_cohort(["p1", "p2"], [120.0], [1, 0], [], landmark_time=99.0, feature_keys=["x"])
    with pytest.raises(ValidationError):
        build_landmark_cohort(["p1", "p1"], [120.0, 130.0], [1, 0], [], landmark_time=99.0, feature_keys=["x"])

    # Malformed longitudinal records
    for bad_rec in ("not-a-dict", {"patient_id": "p1"}, {"time": 10.0}, {"patient_id": "p1", "time": 10.0, "values": "bad"}, {"patient_id": "p1", "time": float("nan"), "values": {}}):
        with pytest.raises(ValidationError):
            build_landmark_cohort(["p1"], [120.0], [1], [bad_rec], landmark_time=99.0, feature_keys=["x"])

    # Boundary timestamps (before/at/after landmark), same-timestamp ties, tiny positive residual, and future-poisoning invariance!
    base_recs = [
        {"patient_id": "p_after", "time": 50.0, "values": {"m": 1.0}},
        {"patient_id": "p_after", "time": 99.0, "values": {"m": 2.0}},
        {"patient_id": "p_after", "time": 99.0, "values": {"m": 3.5}},  # later entry at exact landmark tie
        {"patient_id": "p_after", "time": 105.0, "values": {"m": 777.0}},
        {"patient_id": "p_tiny", "time": 99.0, "values": {"m": 4.0}},
    ]
    poison_recs = list(base_recs) + [{"patient_id": "p_after", "time": 150.0, "values": {"m": -1e9}}]
    c1 = build_landmark_cohort(
        ["p_before", "p_at", "p_after", "p_cens_at", "p_tiny"],
        [80.0, 99.0, 150.0, 99.0, 99.0 + 1e-12],
        [1, 1, 1, 0, 0],
        base_recs,
        landmark_time=99.0,
        feature_keys=["m"],
    )
    c2 = build_landmark_cohort(
        ["p_before", "p_at", "p_after", "p_cens_at", "p_tiny"],
        [80.0, 99.0, 150.0, 99.0, 99.0 + 1e-12],
        [1, 1, 1, 0, 0],
        poison_recs,
        landmark_time=99.0,
        feature_keys=["m"],
    )
    assert c1["patient_ids"] == ["p_after", "p_tiny"]
    assert c1["subjects_excluded_at_or_before_landmark"] == 3
    assert all(rt > 0.0 for rt in c1["residual_times"])
    assert c1["features"] == c2["features"] == [[3.5, 3.0], [4.0, 1.0]]
    assert c1["residual_times"] == c2["residual_times"]
    assert c2["post_landmark_records_dropped"] == 2
