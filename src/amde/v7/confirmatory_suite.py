"""Phase 6 Pristine Confirmatory OOD Suite (C1..C8) for AMDE V7 Omega.

Protocol Isolation & Scientific Governance:
- Completely disjoint from Discovery (D1-D6), Validation (V1-V4), Sealed OOD (OOD1-OOD8),
  and Adversarial Training (ADV_*) task families.
- Intended for a SINGLE confirmatory evaluation after all hyperparameter/mechanism decisions
  are frozen. Never tune algorithms, hyperparameters, or track toggles on C1..C8.
- Guarded in-process by `ConfirmatoryOODGuard` (single-use token + overlap check against
  all training/validation/OOD/adversarial task IDs). Note: this is a software workflow
  guard, not a hardware DRM or adversarial anti-tamper mechanism.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from typing import Sequence

import numpy as np

from amde._native_runtime import preload_lightgbm_runtime

preload_lightgbm_runtime()

from sklearn.datasets import load_iris, load_linnerud
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from amde.v6.benchmarks import (
    OptimizationTask,
    _build_ood_tasks,
    build_discovery_tasks,
    build_validation_tasks,
)


def _make_c1_smoothed_l1_lasso(seed: int = 401) -> OptimizationTask:
    task_id = "C1_smoothed_l1_lasso"
    dim, n_samples, steps = 24, 240, 100
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, dim)
    w_true = np.zeros(dim, dtype=np.float64)
    w_true[:6] = rng.randn(6) * 1.4
    y = X @ w_true + rng.randn(n_samples) * 0.25
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
    init_x = np.zeros(dim, dtype=np.float64)
    eps = 1e-3
    lam = 0.04
    y_te_var = float(np.var(y_te) + 1e-8)

    def lg(w: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        diff = X_tr @ w - y_tr
        smooth_l1 = np.sqrt(w * w + eps * eps) - eps
        loss = float(0.5 * np.mean(diff * diff) + lam * np.mean(smooth_l1))
        grad = (X_tr.T @ diff) / len(X_tr) + (lam / dim) * (w / np.sqrt(w * w + eps * eps))
        return loss, grad

    def eval_test(w: np.ndarray) -> float:
        mse = float(np.mean((X_te @ w - y_te) ** 2))
        return max(0.0, 1.0 - mse / y_te_var)

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="sparse_smoothed_l1_regression",
        dim=dim,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="test_r2_clamped",
        provenance_sha256=prov,
    )


def _make_c2_highdim_l2_logreg(seed: int = 402) -> OptimizationTask:
    task_id = "C2_highdim_l2_logreg"
    dim, n_samples, steps = 64, 280, 100
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, dim)
    w_true = rng.randn(dim) * (0.9 / math.sqrt(dim))
    logits = X @ w_true
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.rand(n_samples) < probs).astype(np.float64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    init_x = np.zeros(dim, dtype=np.float64)
    lam = 0.01

    def lg(w: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        z = np.clip(X_tr @ w, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(
            -np.mean(y_tr * np.log(p + 1e-12) + (1.0 - y_tr) * np.log(1.0 - p + 1e-12))
            + 0.5 * lam * np.mean(w * w)
        )
        grad = (X_tr.T @ (p - y_tr)) / len(X_tr) + lam * w / dim
        return loss, grad

    def eval_test(w: np.ndarray) -> float:
        preds = (X_te @ w >= 0.0).astype(np.float64)
        return float(np.mean(preds == y_te))

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="highdim_binary_classification",
        dim=dim,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="test_accuracy",
        provenance_sha256=prov,
    )


def _make_c3_poisson_glm_count(seed: int = 403) -> OptimizationTask:
    task_id = "C3_poisson_glm_count"
    dim, n_samples, steps = 16, 220, 100
    rng = np.random.RandomState(seed)
    X = rng.randn(n_samples, dim)
    X /= math.sqrt(dim)
    w_true = rng.randn(dim) * 0.8
    true_eta = np.clip(X @ w_true, -2.5, 2.5)
    y = rng.poisson(np.exp(true_eta)).astype(np.float64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
    init_x = np.zeros(dim, dtype=np.float64)
    lam = 0.01
    # Constant part of Poisson KL deviance >= 0
    dev_const_tr = np.where(y_tr > 0.0, y_tr * (np.log(np.maximum(y_tr, 1.0)) - 1.0), 0.0)
    mean_y_te = max(1e-6, float(np.mean(y_te)))
    null_dev_te = float(
        np.mean(mean_y_te - y_te * math.log(mean_y_te) + np.where(y_te > 0.0, y_te * (np.log(np.maximum(y_te, 1.0)) - 1.0), 0.0))
        + 1e-8
    )

    def lg(w: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        eta = np.clip(X_tr @ w, -6.0, 6.0)
        rate = np.exp(eta)
        loss = float(np.mean(rate - y_tr * eta + dev_const_tr) + 0.5 * lam * np.mean(w * w))
        grad = (X_tr.T @ (rate - y_tr)) / len(X_tr) + lam * w / dim
        return max(0.0, loss), grad

    def eval_test(w: np.ndarray) -> float:
        eta = np.clip(X_te @ w, -6.0, 6.0)
        rate = np.exp(eta)
        dev_te = float(
            np.mean(rate - y_te * eta + np.where(y_te > 0.0, y_te * (np.log(np.maximum(y_te, 1.0)) - 1.0), 0.0))
        )
        return max(0.0, min(1.0, 1.0 - dev_te / null_dev_te))

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="poisson_count_glm",
        dim=dim,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="explained_deviance",
        provenance_sha256=prov,
    )


def _make_c4_iris_mlp_3class(seed: int = 404) -> OptimizationTask:
    task_id = "C4_iris_mlp_3class"
    hidden, steps = 12, 100
    data = load_iris()
    X_raw = np.asarray(data.data, dtype=np.float64)
    y_raw = np.asarray(data.target, dtype=np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X_raw, y_raw, test_size=0.20, random_state=seed, stratify=y_raw)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    d_in, n_out = X_tr.shape[1], 3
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
        idx = srng.choice(len(X_tr), size=batch_size, replace=False)
        Xb, yb = X_tr[idx], y_tr[idx]
        h = np.tanh(np.clip(Xb @ W1_ + b1_, -20.0, 20.0))
        out = np.clip(h @ W2_ + b2_, -20.0, 20.0)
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
        preds = np.argmax(out, axis=1)
        return float(np.mean(preds == y_te))

    prov = hashlib.sha256(f"{task_id}:iris:{hidden}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="sklearn_mlp_iris",
        dim=len(init_x),
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="test_accuracy",
        provenance_sha256=prov,
    )


def _make_c5_linnerud_multioutput_mlp(seed: int = 405) -> OptimizationTask:
    task_id = "C5_linnerud_multioutput_mlp"
    hidden, steps = 8, 100
    data = load_linnerud()
    X_raw = np.asarray(data.data, dtype=np.float64)
    Y_raw = np.asarray(data.target, dtype=np.float64)
    X_tr, X_te, Y_tr, Y_te = train_test_split(X_raw, Y_raw, test_size=0.25, random_state=seed)
    xs = StandardScaler().fit(X_tr)
    ys = StandardScaler().fit(Y_tr)
    X_tr_n = xs.transform(X_tr)
    X_te_n = xs.transform(X_te)
    Y_tr_n = ys.transform(Y_tr)
    Y_te_n = ys.transform(Y_te)

    d_in, n_out = X_tr_n.shape[1], Y_tr_n.shape[1]
    rng = np.random.RandomState(seed)
    W1 = rng.randn(d_in, hidden) * math.sqrt(2.0 / d_in)
    b1 = np.zeros(hidden, dtype=np.float64)
    W2 = rng.randn(hidden, n_out) * math.sqrt(1.0 / hidden)
    b2 = np.zeros(n_out, dtype=np.float64)
    init_x = np.concatenate([W1.ravel(), b1, W2.ravel(), b2])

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
        h = np.tanh(np.clip(X_tr_n @ W1_ + b1_, -20.0, 20.0))
        out = np.clip(h @ W2_ + b2_, -20.0, 20.0)
        diff = out - Y_tr_n
        loss = float(0.5 * np.mean(diff * diff) + 1e-4 * (np.mean(W1_ ** 2) + np.mean(W2_ ** 2)))
        dout = diff / diff.size
        gW2 = h.T @ dout + 2e-4 * W2_ / W2_.size
        gb2 = np.sum(dout, axis=0)
        dh = (dout @ W2_.T) * (1.0 - h * h)
        gW1 = X_tr_n.T @ dh + 2e-4 * W1_ / W1_.size
        gb1 = np.sum(dh, axis=0)
        return loss, np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])

    def eval_test(theta: np.ndarray) -> float:
        W1_, b1_, W2_, b2_ = _unpack(theta)
        h = np.tanh(np.clip(X_te_n @ W1_ + b1_, -20.0, 20.0))
        out = np.clip(h @ W2_ + b2_, -20.0, 20.0)
        mse = float(np.mean((out - Y_te_n) ** 2))
        var_te = float(np.mean(np.var(Y_te_n, axis=0)) + 1e-8)
        return max(0.0, 1.0 - mse / var_te)

    prov = hashlib.sha256(f"{task_id}:linnerud:{hidden}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="sklearn_mlp_linnerud_multioutput",
        dim=len(init_x),
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="multioutput_r2_clamped",
        provenance_sha256=prov,
    )


def _make_c6_aniso_zakharov(seed: int = 406) -> OptimizationTask:
    task_id = "C6_aniso_zakharov"
    dim, steps = 20, 120
    rng = np.random.RandomState(seed)
    x_star = rng.randn(dim) * 0.6
    init_x = x_star + rng.randn(dim) * 0.7
    weights = np.linspace(0.25, 1.25, num=dim) / math.sqrt(dim)

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        z = x - x_star
        s = float(np.dot(weights, z))
        loss = float(np.mean(z * z) + s * s + s ** 4)
        grad = (2.0 / dim) * z + (2.0 * s + 4.0 * (s ** 3)) * weights
        return loss, grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="nonseparable_zakharov",
        dim=dim,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        provenance_sha256=prov,
    )


def _make_c7_shifted_styblinski_tang(seed: int = 407) -> OptimizationTask:
    task_id = "C7_shifted_styblinski_tang"
    dim, steps = 16, 100
    rng = np.random.RandomState(seed)
    shift = rng.uniform(-0.8, 0.8, size=dim)
    init_x = rng.uniform(-2.2, 2.2, size=dim)
    # Global minimum of 0.5*(z^4 - 16*z^2 + 5*z) per dim is -39.16616570377142
    floor_shift = 39.16617

    def lg(x: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        z = x - shift
        z2 = z * z
        loss = float(np.mean(0.5 * (z2 * z2 - 16.0 * z2 + 5.0 * z) + floor_shift))
        grad = (2.0 * z * z2 - 16.0 * z + 2.5) / dim
        return max(1e-8, loss), grad

    prov = hashlib.sha256(f"{task_id}:{dim}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="nonconvex_multimodal_styblinski",
        dim=dim,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        provenance_sha256=prov,
    )


def _make_c8_noisy_lowrank_completion(seed: int = 408) -> OptimizationTask:
    task_id = "C8_noisy_lowrank_completion"
    m_rows, rank, steps = 10, 3, 120
    half = m_rows * rank
    rng = np.random.RandomState(seed)
    U_t = rng.randn(m_rows, rank) * 0.75
    V_t = rng.randn(m_rows, rank) * 0.75
    M_clean = U_t @ V_t.T
    mask_obs = (rng.rand(m_rows, m_rows) < 0.65).astype(np.float64)
    M_obs = M_clean + rng.randn(m_rows, m_rows) * 0.05
    init_x = rng.randn(2 * half) * 0.45
    unobs_mask = 1.0 - mask_obs
    n_obs = max(1.0, float(np.sum(mask_obs)))
    n_unobs = max(1.0, float(np.sum(unobs_mask)))
    clean_unobs_var = float(np.sum(unobs_mask * (M_clean - np.mean(M_clean)) ** 2) / n_unobs + 1e-8)

    def lg(theta: np.ndarray, step: int, srng: np.random.RandomState) -> tuple[float, np.ndarray]:
        U = theta[:half].reshape(m_rows, rank)
        V = theta[half:].reshape(m_rows, rank)
        err = mask_obs * (U @ V.T - M_obs)
        loss = float(0.5 * np.sum(err * err) / n_obs + 5e-4 * (np.mean(U * U) + np.mean(V * V)))
        gU = (err @ V) / n_obs + 1e-3 * U / half
        gV = (err.T @ U) / n_obs + 1e-3 * V / half
        return loss, np.concatenate([gU.ravel(), gV.ravel()])

    def eval_test(theta: np.ndarray) -> float:
        U = theta[:half].reshape(m_rows, rank)
        V = theta[half:].reshape(m_rows, rank)
        diff_unobs = unobs_mask * (U @ V.T - M_clean)
        mse_unobs = float(np.sum(diff_unobs * diff_unobs) / n_unobs)
        return max(0.0, 1.0 - mse_unobs / clean_unobs_var)

    prov = hashlib.sha256(f"{task_id}:{m_rows}:{rank}:{steps}:{seed}".encode()).hexdigest()
    return OptimizationTask(
        task_id=task_id,
        tier="confirmatory_ood",
        domain="noisy_matrix_completion",
        dim=2 * half,
        steps=steps,
        seed=seed,
        init_x=init_x,
        loss_and_grad=lg,
        eval_fn=eval_test,
        target_metric_name="heldout_matrix_r2_clamped",
        provenance_sha256=prov,
    )


def _build_confirmatory_tasks() -> list[OptimizationTask]:
    tasks = [
        _make_c1_smoothed_l1_lasso(401),
        _make_c2_highdim_l2_logreg(402),
        _make_c3_poisson_glm_count(403),
        _make_c4_iris_mlp_3class(404),
        _make_c5_linnerud_multioutput_mlp(405),
        _make_c6_aniso_zakharov(406),
        _make_c7_shifted_styblinski_tang(407),
        _make_c8_noisy_lowrank_completion(408),
    ]
    return tasks


def compute_confirmatory_suite_sha256(tasks: Sequence[OptimizationTask] | None = None) -> str:
    resolved = list(tasks) if tasks is not None else _build_confirmatory_tasks()
    manifest = [
        {
            "task_id": t.task_id,
            "tier": t.tier,
            "domain": t.domain,
            "dim": int(t.dim),
            "steps": int(t.steps),
            "seed": int(t.seed),
            "target_metric_name": t.target_metric_name,
            "provenance_sha256": t.provenance_sha256,
        }
        for t in resolved
    ]
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


CONFIRMATORY_SUITE_SHA256: str = compute_confirmatory_suite_sha256()


class ConfirmatoryOODGuard:
    """In-process single-use token guard enforcing C1..C8 isolation from D/V/OOD/ADV suites.

    Software workflow guard only: protects accidental reuse of confirmatory problems during
    discovery or hyperparameter iteration inside a process; not a cryptographic DRM barrier.
    """

    def __init__(self) -> None:
        self._token = secrets.token_hex(16)
        self._opened = False
        self._tasks = _build_confirmatory_tasks()
        self._validate_disjointness()

    def _validate_disjointness(self) -> None:
        forbidden_ids = {
            *(t.task_id for t in build_discovery_tasks()),
            *(t.task_id for t in build_validation_tasks()),
            *(t.task_id for t in _build_ood_tasks()),
        }
        c_ids = [t.task_id for t in self._tasks]
        if len(c_ids) != len(set(c_ids)):
            raise AssertionError("Duplicate task_id detected inside confirmatory suite C1..C8.")
        overlap = set(c_ids) & forbidden_ids
        if overlap:
            raise AssertionError(f"Confirmatory suite overlaps with non-confirmatory tasks: {sorted(overlap)}")
        for tid in c_ids:
            if not tid.startswith("C"):
                raise AssertionError(f"Confirmatory task ID must start with 'C': {tid}")
            if tid.startswith(("ADV_", "D", "V", "OOD")):
                raise AssertionError(f"Forbidden prefix in confirmatory task ID: {tid}")

    @property
    def token(self) -> str:
        return self._token

    @property
    def is_opened(self) -> bool:
        return self._opened

    @property
    def suite_sha256(self) -> str:
        return compute_confirmatory_suite_sha256(self._tasks)

    def open_tasks(self, token: str) -> list[OptimizationTask]:
        if not secrets.compare_digest(str(token), self._token):
            raise PermissionError("Invalid authorization token for ConfirmatoryOODGuard.")
        if self._opened:
            raise RuntimeError(
                "ConfirmatoryOODGuard has already been opened; repeated openings in the same evaluation flow are forbidden."
            )
        self._opened = True
        return list(self._tasks)


__all__ = [
    "CONFIRMATORY_SUITE_SHA256",
    "ConfirmatoryOODGuard",
    "compute_confirmatory_suite_sha256",
]
