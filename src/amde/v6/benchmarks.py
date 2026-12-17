"""Three-tier zero-leakage optimization & learning benchmarks for AMDE v6.

Partitions problem families cleanly into:
- Discovery (D1-D6): seen during search & constant polishing.
- Validation (V1-V4): seen strictly post-search for finalist & scalar lr selection.
- Sealed OOD (OOD1-OOD8): wrapped behind single-use token-gated SealedOODSuite.
"""

from __future__ import annotations

import hashlib
import math
import secrets
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from amde._native_runtime import preload_lightgbm_runtime

preload_lightgbm_runtime()

from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .ir import AlgIRProgram, CandidateDivergenceError, OptimizerState, step_program


@dataclass(frozen=True)
class OptimizationTask:
    task_id: str
    tier: str
    domain: str
    dim: int
    steps: int
    seed: int
    init_x: np.ndarray
    loss_and_grad: Callable[[np.ndarray, int, np.random.RandomState], tuple[float, np.ndarray]]
    eval_fn: Optional[Callable[[np.ndarray], float]] = None
    target_metric_name: str = "loss"
    provenance_sha256: str = ""


def _make_ill_conditioned_quad(
    task_id: str,
    tier: str,
    *,
    dim: int,
    cond: float,
    steps: int,
    seed: int,
    noise_std: float = 0.0,
    heavy_tail: bool = False,
    drift_rate: float = 0.0,
) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    q, _ = np.linalg.qr(rng.randn(dim, dim))
    eigs = np.geomspace(1.0, cond, num=dim)
    hess = (q * eigs) @ q.T
    x_star = rng.randn(dim) * 1.2
    init_x = rng.randn(dim) * 1.5

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        target = x_star + (drift_rate * step) * np.ones(dim) if drift_rate else x_star
        diff = x - target
        grad = hess @ diff
        loss = 0.5 * float(diff @ grad)
        if noise_std > 0.0:
            if heavy_tail:
                noise = srng.standard_t(df=3, size=dim) * (noise_std * 0.4)
            else:
                noise = srng.randn(dim) * noise_std
            grad = grad + noise
        return loss, grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{cond}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier=tier,
        domain="quadratic_stochastic" if noise_std > 0 else ("nonstationary" if drift_rate > 0 else "quadratic"),
        dim=dim,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        provenance_sha256=prov,
    )


def _make_rosenbrock(task_id: str, tier: str, *, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    init_x = rng.uniform(-1.5, 1.5, size=dim)

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        xc = np.clip(x, -50.0, 50.0)
        x0, x1 = xc[:-1], xc[1:]
        t1 = x1 - x0 * x0
        t2 = 1.0 - x0
        loss = float(np.sum(100.0 * t1 * t1 + t2 * t2)) / max(1, dim - 1)
        grad = np.zeros_like(xc)
        grad[:-1] += (-400.0 * x0 * t1 - 2.0 * t2) / max(1, dim - 1)
        grad[1:] += (200.0 * t1) / max(1, dim - 1)
        return loss, grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="nonconvex_valley", dim=dim, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_imbalanced_logreg(task_id: str, tier: str, *, n_samples: int, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, dim)
    true_w = rng.randn(dim) * 0.8
    logits = X @ true_w - 1.2
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    y = (rng.rand(n_samples) < probs).astype(np.float64)
    init_x = np.zeros(dim + 1, dtype=np.float64)

    def lg(theta: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        w, b = theta[:-1], theta[-1]
        z = np.clip(X @ w + b, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(-np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12)) + 0.005 * np.mean(w * w))
        err = (p - y) / n_samples
        gw = X.T @ err + 0.01 * w / len(w)
        gb = float(np.sum(err))
        return loss, np.concatenate([gw, [gb]])

    prov = hashlib.sha256(f"{task_id}:{n_samples}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="binary_classification", dim=dim + 1, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_huber_sparse(task_id: str, tier: str, *, n_samples: int, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, dim)
    w_true = np.zeros(dim)
    w_true[:3] = [2.0, -1.5, 1.0]
    y = X @ w_true + 0.2 * rng.randn(n_samples)
    y[:8] += 12.0  # Sparse label outliers
    init_x = rng.randn(dim) * 0.3
    delta = 1.0

    def lg(w: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        r = X @ w - y
        abs_r = np.abs(r)
        quad = abs_r <= delta
        loss_vec = np.where(quad, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
        # Smooth L1 penalty via sqrt(w^2 + 1e-4)
        l1_smooth = np.sqrt(w * w + 1e-4)
        loss = float(np.mean(loss_vec) + 0.05 * np.sum(l1_smooth))
        dr = np.where(quad, r, delta * np.sign(r)) / n_samples
        grad = X.T @ dr + 0.05 * w / l1_smooth
        return loss, grad

    prov = hashlib.sha256(f"{task_id}:{n_samples}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="robust_sparse_regression", dim=dim, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_rastrigin_basin(task_id: str, tier: str, *, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    shift = rng.uniform(-0.8, 0.8, size=dim)
    init_x = rng.uniform(-2.0, 2.0, size=dim)

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        z = x - shift
        loss = float(np.mean(z * z + 0.4 * (1.0 - np.cos(2.0 * math.pi * z))))
        grad = (2.0 * z + 0.8 * math.pi * np.sin(2.0 * math.pi * z)) / dim
        return loss, grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="multimodal", dim=dim, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_aniso_quartic(task_id: str, tier: str, *, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    scales = np.geomspace(0.5, 25.0, num=dim)
    x_star = rng.randn(dim) * 0.8
    init_x = rng.randn(dim) * 1.2

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        z = x - x_star
        loss = float(0.5 * np.mean(scales * (z ** 2)) + 0.1 * np.mean((z ** 4)))
        grad = (scales * z + 0.4 * (z ** 3)) / dim
        return loss, grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="quartic", dim=dim, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_softmax_4class(task_id: str, tier: str, *, n_samples: int, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    n_cls = 4
    X = rng.randn(n_samples, dim)
    W_true = rng.randn(dim, n_cls) * 1.1
    logits = X @ W_true
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(n_cls, p=p) for p in probs], dtype=np.int64)
    init_x = np.zeros(dim * n_cls + n_cls, dtype=np.float64)

    def lg(theta: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        W = theta[: dim * n_cls].reshape(dim, n_cls)
        b = theta[dim * n_cls :]
        z = np.clip(X @ W + b, -25.0, 25.0)
        z -= np.max(z, axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / np.sum(ez, axis=1, keepdims=True)
        loss = float(-np.mean(np.log(p[np.arange(n_samples), y] + 1e-12)) + 0.005 * np.mean(W * W))
        p_diff = p.copy()
        p_diff[np.arange(n_samples), y] -= 1.0
        p_diff /= n_samples
        gW = X.T @ p_diff + 0.01 * W / W.size
        gb = np.sum(p_diff, axis=0)
        return loss, np.concatenate([gW.ravel(), gb])

    prov = hashlib.sha256(f"{task_id}:{n_samples}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="multiclass_classification", dim=dim * n_cls + n_cls, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_saddle_chain(task_id: str, tier: str, *, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    init_x = np.full(dim, 0.25) + 0.1 * rng.randn(dim)

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        xc = np.clip(x, -20.0, 20.0)
        # Non-convex saddle landscape: x0^2 - x1^2 smoothed with quartic confinement + coupling
        s_loss = 0.0
        grad = np.zeros_like(xc)
        for i in range(0, dim - 1, 2):
            u, v = xc[i], xc[i + 1]
            s_loss += 0.25 * (u ** 4 + v ** 4) + 0.5 * (u * u - 1.5 * v * v) + 0.2 * (u - v - 0.8) ** 2
            grad[i] += u ** 3 + u + 0.4 * (u - v - 0.8)
            grad[i + 1] += v ** 3 - 1.5 * v - 0.4 * (u - v - 0.8)
        # Shift by known lower bound so loss >= 0 cleanly
        loss = float(s_loss / max(1, dim // 2) + 0.65)
        grad /= max(1, dim // 2)
        return max(1e-6, loss), grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="nonconvex_saddle", dim=dim, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_real_sklearn_mlp_task(
    task_id: str,
    tier: str,
    dataset_name: str,
    *,
    hidden: int,
    steps: int,
    seed: int,
) -> OptimizationTask:
    if dataset_name == "breast_cancer":
        data = load_breast_cancer()
        is_reg = False
    elif dataset_name == "wine":
        data = load_wine()
        is_reg = False
    elif dataset_name == "digits":
        data = load_digits()
        is_reg = False
    elif dataset_name == "diabetes":
        data = load_diabetes()
        is_reg = True
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    X_raw = np.asarray(data.data, dtype=np.float64)
    y_raw = np.asarray(data.target)
    strat = None if is_reg else y_raw
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.20, random_state=seed, stratify=strat)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    if is_reg:
        y_mean, y_std = float(np.mean(y_tr)), float(np.std(y_tr) + 1e-8)
        y_tr_n = ((y_tr - y_mean) / y_std).astype(np.float64)
        y_te_n = ((y_te - y_mean) / y_std).astype(np.float64)
        n_out = 1
    else:
        n_cls = len(np.unique(y_raw))
        n_out = 1 if n_cls == 2 else n_cls
        y_tr_n = y_tr.astype(np.int64)
        y_te_n = y_te.astype(np.int64)

    d_in = X_tr.shape[1]
    rng = np.random.RandomState(seed)
    W1 = rng.randn(d_in, hidden) * math.sqrt(2.0 / d_in)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = rng.randn(hidden, n_out) * math.sqrt(1.0 / hidden)
    b2 = np.zeros(n_out, dtype=np.float64)
    init_x = np.concatenate([W1.ravel(), b1, W2.ravel(), b2])
    batch_size = min(64, len(X_tr))

    def _unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        i1 = d_in * hidden
        i2 = i1 + hidden
        i3 = i2 + hidden * n_out
        return (
            theta[:i1].reshape(d_in, hidden),
            theta[i1:i2],
            theta[i2:i3].reshape(hidden, n_out),
            theta[i3:],
        )

    def lg(theta: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        W1_, b1_, W2_, b2_ = _unpack(theta)
        idx = srng.choice(len(X_tr), size=batch_size, replace=False) if len(X_tr) > batch_size else np.arange(len(X_tr))
        Xb = X_tr[idx]
        yb = y_tr_n[idx]
        h_pre = np.clip(Xb @ W1_ + b1_, -20.0, 20.0)
        h = np.tanh(h_pre)
        out = np.clip(h @ W2_ + b2_, -20.0, 20.0)

        if is_reg:
            diff = (out.ravel() - yb) / len(Xb)
            loss = float(0.5 * np.mean((out.ravel() - yb) ** 2) + 1e-4 * (np.mean(W1_ ** 2) + np.mean(W2_ ** 2)))
            dout = diff[:, None]
        elif n_out == 1:
            p = 1.0 / (1.0 + np.exp(-out.ravel()))
            loss = float(-np.mean(yb * np.log(p + 1e-12) + (1.0 - yb) * np.log(1.0 - p + 1e-12)) + 1e-4 * (np.mean(W1_ ** 2) + np.mean(W2_ ** 2)))
            dout = ((p - yb) / len(Xb))[:, None]
        else:
            z = out - np.max(out, axis=1, keepdims=True)
            ez = np.exp(z)
            p = ez / np.sum(ez, axis=1, keepdims=True)
            loss = float(-np.mean(np.log(p[np.arange(len(Xb)), yb] + 1e-12)) + 1e-4 * (np.mean(W1_ ** 2) + np.mean(W2_ ** 2)))
            p[np.arange(len(Xb)), yb] -= 1.0
            dout = p / len(Xb)

        gW2 = h.T @ dout + 2e-4 * W2_ / W2_.size
        gb2 = np.sum(dout, axis=0)
        dh = (dout @ W2_.T) * (1.0 - h * h)
        gW1 = Xb.T @ dh + 2e-4 * W1_ / W1_.size
        gb1 = np.sum(dh, axis=0)
        return loss, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

    def eval_test(theta: np.ndarray) -> float:
        W1_, b1_, W2_, b2_ = _unpack(theta)
        h = np.tanh(np.clip(X_te @ W1_ + b1_, -20.0, 20.0))
        out = np.clip(h @ W2_ + b2_, -20.0, 20.0)
        if is_reg:
            mse = float(np.mean((out.ravel() - y_te_n) ** 2))
            return max(0.0, 1.0 - mse)
        if n_out == 1:
            preds = (out.ravel() >= 0.0).astype(np.int64)
            return float(np.mean(preds == y_te_n))
        preds = np.argmax(out, axis=1)
        return float(np.mean(preds == y_te_n))

    prov = hashlib.sha256(f"{task_id}:{dataset_name}:{hidden}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier=tier,
        domain=f"sklearn_mlp_{dataset_name}",
        dim=len(init_x),
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="r2_like" if is_reg else "test_accuracy",
        provenance_sha256=prov,
    )


def _make_matrix_factorization(task_id: str, tier: str, *, m_rows: int = 10, rank: int = 3, steps: int = 120, seed: int = 42) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    U_t = rng.randn(m_rows, rank) * 0.8
    V_t = rng.randn(m_rows, rank) * 0.8
    M = U_t @ V_t.T
    init_x = rng.randn(2 * m_rows * rank) * 0.5
    half = m_rows * rank

    def lg(theta: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        U = theta[:half].reshape(m_rows, rank)
        V = theta[half:].reshape(m_rows, rank)
        err = U @ V.T - M
        loss = float(0.5 * np.mean(err * err) + 1e-4 * (np.mean(U * U) + np.mean(V * V)))
        gU = (err @ V) / err.size + 2e-4 * U / half
        gV = (err.T @ U) / err.size + 2e-4 * V / half
        return loss, np.concatenate([gU.ravel(), gV.ravel()])

    prov = hashlib.sha256(f"{task_id}:{m_rows}:{rank}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="bilinear_factorization", dim=2 * half, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def _make_shifted_griewank(task_id: str, tier: str, *, dim: int, steps: int, seed: int) -> OptimizationTask:
    rng = np.random.RandomState(seed)
    shift = rng.uniform(-1.2, 1.2, size=dim)
    init_x = rng.uniform(-3.0, 3.0, size=dim)
    inv_sqrt = 1.0 / np.sqrt(np.arange(1, dim + 1, dtype=np.float64))

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        z = x - shift
        cos_vec = np.cos(z * inv_sqrt)
        prod_cos = float(np.prod(cos_vec))
        loss = float(np.sum(z * z) / 200.0 - prod_cos + 1.0)
        grad = np.zeros_like(z)
        for i in range(dim):
            c_i = cos_vec[i]
            others = prod_cos / c_i if abs(c_i) > 1e-12 else float(np.prod(np.delete(cos_vec, i)))
            grad[i] = z[i] / 100.0 + others * math.sin(z[i] * inv_sqrt[i]) * inv_sqrt[i]
        return max(1e-6, loss), grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(task_id=task_id, tier=tier, domain="multimodal_nonseparable", dim=dim, steps=steps, seed=seed, init_x=init_x, loss_and_grad=lg, provenance_sha256=prov)


def build_discovery_tasks() -> list[OptimizationTask]:
    return [
        _make_ill_conditioned_quad("D1_ill_cond_quad", "discovery", dim=10, cond=1000.0, steps=60, seed=101),
        _make_rosenbrock("D2_rosenbrock", "discovery", dim=8, steps=80, seed=102),
        _make_ill_conditioned_quad("D3_noisy_quad", "discovery", dim=10, cond=200.0, steps=70, seed=103, noise_std=0.25),
        _make_imbalanced_logreg("D4_imbalanced_logreg", "discovery", n_samples=180, dim=10, steps=60, seed=104),
        _make_huber_sparse("D5_huber_sparse", "discovery", n_samples=160, dim=10, steps=60, seed=105),
        _make_rastrigin_basin("D6_rastrigin_basin", "discovery", dim=8, steps=70, seed=106),
    ]


def build_validation_tasks() -> list[OptimizationTask]:
    return [
        _make_aniso_quartic("V1_aniso_quartic", "validation", dim=12, steps=80, seed=201),
        _make_softmax_4class("V2_softmax_4class", "validation", n_samples=220, dim=10, steps=70, seed=202),
        _make_saddle_chain("V3_saddle_chain", "validation", dim=10, steps=80, seed=203),
        _make_ill_conditioned_quad("V4_heavy_tail_noise", "validation", dim=12, cond=300.0, steps=80, seed=204, noise_std=0.35, heavy_tail=True),
    ]


def _build_ood_tasks() -> list[OptimizationTask]:
    return [
        _make_ill_conditioned_quad("OOD1_highdim_quad", "sealed_ood", dim=50, cond=5000.0, steps=120, seed=301),
        _make_real_sklearn_mlp_task("OOD2_breast_cancer_mlp", "sealed_ood", "breast_cancer", hidden=16, steps=100, seed=302),
        _make_real_sklearn_mlp_task("OOD3_wine_mlp", "sealed_ood", "wine", hidden=16, steps=100, seed=303),
        _make_real_sklearn_mlp_task("OOD4_digits_mlp", "sealed_ood", "digits", hidden=24, steps=100, seed=304),
        _make_real_sklearn_mlp_task("OOD5_diabetes_mlp", "sealed_ood", "diabetes", hidden=16, steps=100, seed=305),
        _make_ill_conditioned_quad("OOD6_drifting_optimum", "sealed_ood", dim=16, cond=150.0, steps=120, seed=306, drift_rate=0.015),
        _make_matrix_factorization("OOD7_matrix_factorization", "sealed_ood", m_rows=10, rank=3, steps=120, seed=307),
        _make_shifted_griewank("OOD8_shifted_griewank", "sealed_ood", dim=16, steps=100, seed=308),
    ]


class SealedOODSuite:
    """Token-gated single-use access barrier for strictly held-out OOD problem families."""

    def __init__(self) -> None:
        self._token = secrets.token_hex(16)
        self._opened = False
        self._tasks = _build_ood_tasks()

    @property
    def token(self) -> str:
        return self._token

    @property
    def is_opened(self) -> bool:
        return self._opened

    def open_tasks(self, token: str) -> list[OptimizationTask]:
        if not secrets.compare_digest(str(token), self._token):
            raise PermissionError("Invalid authorization token for SealedOODSuite.")
        if self._opened:
            raise RuntimeError("SealedOODSuite has already been opened; repeated openings are forbidden.")
        self._opened = True
        return list(self._tasks)


def run_program_on_single_task(
    program: AlgIRProgram,
    task: OptimizationTask,
    lr: float,
    *,
    backend: Optional[str] = None,
    compiled: Any = None,
) -> dict[str, Any]:
    """Runs program on one OptimizationTask and computes bounded progress metrics."""
    if backend != "reference_ast" and compiled is None:
        from .backends import compile_program

        compiled = compile_program(program)

    x = task.init_x.copy()
    state = OptimizerState.zeros_like(x)
    srng = np.random.RandomState(task.seed + 17)

    init_loss, init_grad = task.loss_and_grad(x, 0, np.random.RandomState(task.seed))
    if not math.isfinite(init_loss) or not np.all(np.isfinite(init_grad)):
        return {"score": 0.0, "final_loss": float("inf"), "init_loss": float(init_loss), "diverged": True, "test_metric": None}

    losses: list[float] = [float(init_loss)]
    diverged = False
    try:
        x, state, _ = step_program(program, state, init_grad, x, lr=lr, backend=backend, compiled=compiled)
        for step_idx in range(1, task.steps):
            loss_val, grad_val = task.loss_and_grad(x, step_idx, srng)
            if not math.isfinite(loss_val) or not np.all(np.isfinite(grad_val)):
                diverged = True
                break
            losses.append(float(loss_val))
            # Abort early on massive blowup so divergent candidates cost minimal CPU
            if loss_val > max(100.0, init_loss * 50.0 + 25.0):
                diverged = True
                break
            x, state, _ = step_program(program, state, grad_val, x, lr=lr, backend=backend, compiled=compiled)

        if not diverged:
            final_loss, _ = task.loss_and_grad(x, task.steps, srng)
            if not math.isfinite(final_loss):
                diverged = True
            else:
                losses.append(float(final_loss))
    except CandidateDivergenceError:
        diverged = True

    if diverged:
        return {"score": 0.0, "final_loss": float("inf"), "init_loss": float(init_loss), "diverged": True, "test_metric": None}

    tail = losses[max(0, len(losses) - 5) :]
    final_loss = float(sum(tail) / len(tail))
    if final_loss > init_loss * 2.0 + 1.0:
        return {"score": 0.0, "final_loss": final_loss, "init_loss": float(init_loss), "diverged": True, "test_metric": None}

    eps = 1e-6
    log_init = math.log1p(max(0.0, init_loss) + eps)
    log_final = math.log1p(max(0.0, final_loss) + eps)
    loss_progress = max(0.0, min(1.0, (log_init - log_final) / max(1e-6, log_init)))

    test_metric: Optional[float] = None
    if task.eval_fn is not None:
        try:
            test_metric = float(task.eval_fn(x))
            if not math.isfinite(test_metric):
                return {"score": 0.0, "final_loss": final_loss, "init_loss": float(init_loss), "diverged": True, "test_metric": None}
            score = 0.5 * loss_progress + 0.5 * max(0.0, min(1.0, test_metric))
        except Exception:
            return {"score": 0.0, "final_loss": final_loss, "init_loss": float(init_loss), "diverged": True, "test_metric": None}
    else:
        score = loss_progress

    return {
        "score": round(float(score), 6),
        "final_loss": round(float(final_loss), 6),
        "init_loss": round(float(init_loss), 6),
        "diverged": False,
        "test_metric": round(float(test_metric), 6) if test_metric is not None else None,
    }


def evaluate_program_on_tasks(
    program: AlgIRProgram,
    tasks: Sequence[OptimizationTask],
    *,
    lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    fixed_lr: Optional[float] = None,
    backend: Optional[str] = None,
    planner: Any = None,
) -> dict[str, Any]:
    """Evaluates program across tasks, selecting best lr unless fixed_lr is frozen."""
    lrs = [float(fixed_lr)] if fixed_lr is not None else [float(v) for v in lr_grid]
    compiled = None
    if backend != "reference_ast":
        from .backends import compile_program

        compiled = compile_program(program)

    chosen_backend = backend
    if chosen_backend is None and planner is not None and tasks:
        from .planner import WorkloadSpec

        max_dim = max(t.dim for t in tasks)
        max_steps = max(t.steps for t in tasks)
        chosen_backend = planner.plan(
            WorkloadSpec(dim=max_dim, steps=max_steps, num_tasks=len(tasks), num_lrs=len(lrs))
        ).backend

    best_fitness = -1.0
    best_lr = lrs[0]
    best_details: dict[str, dict[str, Any]] = {}
    any_non_divergent = False

    for lr in lrs:
        per_task: dict[str, dict[str, Any]] = {}
        scores: list[float] = []
        div_count = 0
        for task in tasks:
            res = run_program_on_single_task(
                program,
                task,
                lr=lr,
                backend=chosen_backend,
                compiled=compiled,
            )
            per_task[task.task_id] = res
            scores.append(float(res["score"]))
            if res["diverged"]:
                div_count += 1
        mean_score = sum(scores) / max(1, len(scores))
        # Mild stability bonus: penalize partial divergence across tasks
        if div_count > 0:
            mean_score *= max(0.0, 1.0 - 0.15 * div_count)
        if div_count < len(tasks):
            any_non_divergent = True
        if mean_score > best_fitness:
            best_fitness = mean_score
            best_lr = lr
            best_details = per_task

    return {
        "fitness": round(max(0.0, best_fitness), 6),
        "best_lr": best_lr,
        "diverged_all": not any_non_divergent,
        "per_task": best_details,
    }


_WORKER_SUITE_CACHE: dict[str, list[OptimizationTask]] = {}


def _eval_program_on_named_suite(args: tuple[AlgIRProgram, str, tuple[float, ...], Optional[float], str]) -> dict[str, Any]:
    """Top-level pickleable worker evaluating one candidate on a named task suite."""
    import os

    prog, suite_name, lr_grid, fixed_lr, backend = args
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_var, "1")
    tasks = _WORKER_SUITE_CACHE.get(suite_name)
    if tasks is None:
        if suite_name == "discovery":
            tasks = build_discovery_tasks()
        elif suite_name == "validation":
            tasks = build_validation_tasks()
        else:
            raise ValueError(f"Unsupported pickleable suite_name: {suite_name!r}")
        _WORKER_SUITE_CACHE[suite_name] = tasks
    return evaluate_program_on_tasks(
        prog,
        tasks,
        lr_grid=lr_grid,
        fixed_lr=fixed_lr,
        backend=backend,
    )


def evaluate_programs_batch(
    programs: Sequence[AlgIRProgram],
    tasks: Sequence[OptimizationTask],
    *,
    planner: Any = None,
    lr_grid: Sequence[float] = (0.003, 0.01, 0.03, 0.1),
    fixed_lr: Optional[float] = None,
    backend_override: Optional[str] = None,
    task_suite_name: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate a batch of candidate programs using hardware-adaptive sequential or multiprocess dispatch."""
    if not programs:
        return {"results": [], "decision": None}

    from concurrent.futures import ProcessPoolExecutor
    from .planner import AdaptiveExecutionPlanner, WorkloadSpec
    from .scheduler import scoped_thread_limits

    active_planner = planner if planner is not None else AdaptiveExecutionPlanner()
    max_dim = max((t.dim for t in tasks), default=10)
    max_steps = max((t.steps for t in tasks), default=60)
    lrs = (float(fixed_lr),) if fixed_lr is not None else tuple(float(v) for v in lr_grid)
    pickleable = task_suite_name in ("discovery", "validation")
    decision = active_planner.plan(
        WorkloadSpec(
            dim=max_dim,
            steps=max_steps,
            num_tasks=max(1, len(tasks)),
            num_lrs=len(lrs),
            batch_size=len(programs),
            tasks_pickleable=pickleable,
        )
    )
    chosen_backend = backend_override if backend_override is not None else decision.backend

    with scoped_thread_limits(decision.blas_threads):
        if decision.parallel_mode == "processes" and decision.workers > 1 and pickleable and task_suite_name is not None:
            payloads = [(prog, task_suite_name, lrs, fixed_lr, chosen_backend) for prog in programs]
            with ProcessPoolExecutor(max_workers=decision.workers) as pool:
                results = list(pool.map(_eval_program_on_named_suite, payloads))
        else:
            results = [
                evaluate_program_on_tasks(
                    prog,
                    tasks,
                    lr_grid=lrs,
                    fixed_lr=fixed_lr,
                    backend=chosen_backend,
                )
                for prog in programs
            ]
    return {"results": results, "decision": decision.to_dict()}
