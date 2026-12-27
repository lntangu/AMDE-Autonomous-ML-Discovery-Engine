"""Regression tests for Wave 2 (Phase K Rounds 4-6): exact parity, Fenwick, block-Gram, conformal & guards."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import check_grad

from amde_v75.core import ValidationError
from amde_v8 import ranking as rk
from amde_v8 import survival as sv
from amde_v8 import time_series_pack as ts


def _ref_concordance(times: np.ndarray, events: np.ndarray, risks: np.ndarray, weights=None, cutoff=None):
    num = den = 0.0
    pairs = 0
    n = len(times)
    for i in range(n):
        if events[i] != 1 or (cutoff is not None and not (times[i] < cutoff)):
            continue
        w = 1.0 if weights is None else float(weights[i])
        for j in range(n):
            if i == j:
                continue
            if times[i] < times[j] or (times[i] == times[j] and events[j] == 0):
                den += w
                pairs += 1
                if risks[i] > risks[j]:
                    num += w
                elif risks[i] == risks[j]:
                    num += 0.5 * w
    return num, den, pairs


def test_survival_fenwick_and_km_exact_parity_tie_heavy() -> None:
    rng = np.random.default_rng(7)
    for _ in range(30):
        n = int(rng.integers(2, 45))
        t = rng.integers(0, max(2, n // 4), size=n).astype(np.float64)
        e = rng.integers(0, 2, size=n).astype(np.int64)
        r = rng.integers(-2, 3, size=n).astype(np.float64)
        num, den, _ = _ref_concordance(t, e, r)
        ref_h = num / den if den > 0 else 0.5
        assert abs(sv.harrell_c_index(t, e, r) - ref_h) < 1e-12

        tr_t = rng.integers(0, 6, size=25).astype(np.float64)
        tr_e = rng.integers(0, 2, size=25).astype(np.int64)
        km_c = sv.KaplanMeierEstimator().fit(tr_t, 1 - tr_e)
        tau = float(np.quantile(tr_t, 0.9))
        w = 1.0 / (km_c.predict_at_left(t, min_prob=0.05) ** 2)
        nu, du, pu = _ref_concordance(t, e, r, weights=w, cutoff=tau)
        got = sv.uno_ipcw_c_index(tr_t, tr_e, t, e, r, tau=tau, min_g=0.05)
        assert got["pairs_evaluated"] == pu
        assert abs(got["uno_c_index"] - (round(nu / du, 6) if du > 0 else 0.5)) < 1e-12


def test_survival_and_ranking_nonfinite_and_bounds_guards() -> None:
    with pytest.raises(ValidationError):
        sv.KaplanMeierEstimator().fit([1.0, float("nan")], [1, 0])
    with pytest.raises(ValidationError):
        sv.harrell_c_index([1.0, 2.0], [1, 0], [0.1, float("inf")])
    with pytest.raises(ValidationError):
        rk.ndcg_at_k([-1.0, 1.0], [0.2, 0.5])
    with pytest.raises(ValidationError):
        rk.ndcg_at_k([1001.0, 0.0], [0.2, 0.5])
    with pytest.raises(ValidationError):
        rk.batch_ndcg_at_k([[0.0, 1001.0]], [[0.1, 0.2]])
    with pytest.raises(ValidationError):
        rk.bootstrap_query_ci([0.1, 0.2, 0.3], n_boot=0)
    with pytest.raises(ValidationError):
        rk.bootstrap_query_ci([0.1, 0.2, 0.3], n_boot=True)  # type: ignore[arg-type]


def test_block_gram_and_batch_ndcg_exact_parity() -> None:
    rng = np.random.default_rng(19)
    n_u, k, n_it = 80, 5, 6
    Zu = rng.normal(size=(n_u, k))
    Zu[:, -1] = 2.0  # constant feature edge case
    R = rng.normal(size=(n_u, n_it))
    labels = [f"i{j}" for j in range(n_it)]

    X_dense = np.zeros((n_u * n_it, n_it * k), dtype=np.float64)
    for j in range(n_it):
        X_dense[j::n_it, j * k : (j + 1) * k] = Zu
    ids = labels * n_u
    m_d = rk.RegularizedItemResidualRanker(l2_residual=10.0, prior_shrink=5.0).fit(X_dense, R.ravel(), ids)
    m_b = rk.RegularizedItemResidualRanker(l2_residual=10.0, prior_shrink=5.0).fit_block_gram(Zu, R, labels)
    assert float(np.max(np.abs(m_d.w_res_ - m_b.w_res_))) < 1e-11
    pred_d = m_d.predict(X_dense, ids).reshape(n_u, n_it)
    pred_b = m_b.predict_block_gram(Zu, labels)
    assert float(np.max(np.abs(pred_d - pred_b))) < 1e-11

    rels = rng.integers(0, 4, size=(40, 8)).astype(np.float64)
    rels[0, :] = 0.0
    scs = rng.integers(-1, 2, size=(40, 8)).astype(np.float64)
    got = rk.batch_ndcg_at_k(rels, scs, k=10)
    ref = np.array([rk.ndcg_at_k(rels[i], scs[i], k=10) for i in range(40)])
    assert float(np.max(np.abs(got - ref))) < 1e-12
    assert math.isfinite(rk.average_precision_at_k(rels[1], scs[1], k=5))


def test_time_series_guards_and_anomaly_nonfinite() -> None:
    s = [1.0, 1.05, 0.95, 1.0, 1.02, 0.98, 1.0, 1.01, float("nan"), float("inf"), 9.0, 1.0]
    anom = ts.detect_causal_anomalies(s, window=6, z_threshold=3.0)
    assert anom["flags"][8] == 0 and anom["flags"][9] == 0 and anom["flags"][10] == 1
    with pytest.raises(ValidationError):
        ts.online_conformal_calibrate([[0.1]], [5, 4], [[0.0], [0.0]], [[0.0], [0.0]], horizon=1, gap=0, alpha=0.1)
    with pytest.raises(ValidationError):
        ts.online_conformal_calibrate([[0.1]], [1], [[0.0]], [[True]], horizon=1, gap=0, alpha=0.1)
    out = ts.online_conformal_calibrate([[0.1, 0.2]], [1, 2], [[0.0], [0.0]], [[0.1], [0.15]], horizon=1, gap=0, alpha=0.1, policy="aci", return_trace=True)
    assert len(out["trace"]) == 2 and len(out["replay_trace_sha256"]) == 64


def test_gradient_checks_wave1_c4_objectives() -> None:
    rng = np.random.default_rng(99)
    X = rng.normal(size=(50, 4))
    t = np.exp(rng.normal(scale=0.5, size=50))
    e = rng.integers(0, 2, size=50)
    D = rng.normal(scale=10.0, size=(30, 4))

    def _pw(w):
        z = D @ w
        loss = float(np.mean(np.logaddexp(0.0, -z))) + 0.05 * float(w @ w)
        sig = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))
        return loss, (D.T @ (-(1.0 - sig))) / len(D) + 0.1 * w

    assert check_grad(lambda w: _pw(w)[0], lambda w: _pw(w)[1], np.array([2.0, -2.5, 3.0, -1.5])) < 1e-5

    cox = sv.RegularizedCoxPH(l2=0.5).fit(X, t, e)
    aft = sv.WeibullAFT(l2=0.5).fit(X, t, e)
    assert np.all(np.isfinite(cox.predict_risk(X)))
    assert math.exp(-3.0) - 1e-12 <= aft.sigma_ <= math.exp(3.0) + 1e-12
