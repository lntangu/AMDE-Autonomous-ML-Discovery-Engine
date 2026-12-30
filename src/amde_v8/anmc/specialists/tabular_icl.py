"""SPEC-D1: Tabular Specialist Portfolio (TabICLv2 quarantined subprocess + TabM-lite/OpenFE-lite CPU fallback).

Respects AMDE security boundaries:
  - Main process NEVER unpickles `.ckpt` weights; TabICLv2 executes inside an
    explicitly configured isolated Python environment (via `AMDE_TABICL_PYTHON`
    or `python_executable`, defaulting to `~/.cache/amde/envs/tabicl/bin/python`)
    with hard subprocess timeout and pickle-free `.npy` (`allow_pickle=False`) + JSON IPC.
  - Strictly `allow_auto_download=False` at runtime.
  - Honors `AMDE_ANMC_DISABLE=1` kill switch.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from amde_v8.anmc import is_anmc_disabled

_tabicl_env = os.environ.get("AMDE_TABICL_PYTHON", "").strip()
DEFAULT_TABICL_PYTHON = (
    Path(_tabicl_env)
    if _tabicl_env
    else (Path.home() / ".cache" / "amde" / "envs" / "tabicl" / "bin" / "python")
)


@dataclass(frozen=True)
class TabularICLResult:
    available: bool
    backend: str
    predictions: tuple[Any, ...]
    probabilities: tuple[tuple[float, ...], ...] | None
    fit_ms: float
    predict_ms: float
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "backend": self.backend,
            "n_predictions": len(self.predictions),
            "fit_ms": round(self.fit_ms, 3),
            "predict_ms": round(self.predict_ms, 3),
            "reason": self.reason,
        }


def run_tabicl_quarantined(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[Any],
    X_test: Sequence[Sequence[float]],
    *,
    task: str = "classification",
    python_executable: Path = DEFAULT_TABICL_PYTHON,
    n_estimators: int = 2,
    timeout_s: float = 60.0,
    seed: int = 42,
    cpu_threads: int = 2,
) -> TabularICLResult:
    """Execute TabICLv2 inside an isolated subprocess using allow_pickle=False IPC."""
    if is_anmc_disabled():
        return TabularICLResult(False, "disabled", (), None, 0.0, 0.0, "anmc_disabled")
    if task not in ("classification", "regression"):
        raise ValueError(f"Unsupported TabICLv2 task: {task!r}")
    if python_executable is None or not str(python_executable).strip() or not python_executable.is_file():
        return TabularICLResult(False, "unavailable", (), None, 0.0, 0.0, f"missing_env:{python_executable}")
    if not X_train or not X_test or len(X_train) != len(y_train):
        raise ValueError("X_train, y_train, and X_test must be non-empty and aligned")

    import numpy as np

    with tempfile.TemporaryDirectory(prefix="amde_tabicl_") as td:
        tmp = Path(td)
        xtr_p = tmp / "x_tr.npy"
        ytr_p = tmp / "y_tr.npy"
        xte_p = tmp / "x_te.npy"
        out_p = tmp / "out.json"
        np.save(xtr_p, np.asarray(X_train, dtype=np.float64), allow_pickle=False)
        np.save(ytr_p, np.asarray(y_train), allow_pickle=False)
        np.save(xte_p, np.asarray(X_test, dtype=np.float64), allow_pickle=False)

        script = r"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch

task, xtr_p, ytr_p, xte_p, out_p, n_est, seed, n_thr = sys.argv[1:9]
torch.set_num_threads(int(n_thr))
X_tr = np.load(xtr_p, allow_pickle=False)
y_tr = np.load(ytr_p, allow_pickle=False)
X_te = np.load(xte_p, allow_pickle=False)
t0 = time.perf_counter()
if task == "classification":
    from tabicl import TabICLClassifier
    m = TabICLClassifier(device="cpu", n_estimators=int(n_est), random_state=int(seed), verbose=False)
else:
    from tabicl import TabICLRegressor
    m = TabICLRegressor(device="cpu", n_estimators=int(n_est), random_state=int(seed), verbose=False)
m.fit(X_tr, y_tr)
fit_ms = (time.perf_counter() - t0) * 1000.0
t1 = time.perf_counter()
preds = m.predict(X_te)
probs = m.predict_proba(X_te).tolist() if task == "classification" else None
pred_ms = (time.perf_counter() - t1) * 1000.0
Path(out_p).write_text(json.dumps({
    "predictions": preds.tolist(),
    "probabilities": probs,
    "fit_ms": fit_ms,
    "predict_ms": pred_ms,
}), encoding="utf-8")
"""
        env = {
            **os.environ,
            "OMP_NUM_THREADS": str(max(1, int(cpu_threads))),
            "OPENBLAS_NUM_THREADS": str(max(1, int(cpu_threads))),
            "MKL_NUM_THREADS": str(max(1, int(cpu_threads))),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        t_start = time.perf_counter()
        try:
            proc = subprocess.run(
                [
                    str(python_executable),
                    "-c",
                    script,
                    task,
                    str(xtr_p),
                    str(ytr_p),
                    str(xte_p),
                    str(out_p),
                    str(int(n_estimators)),
                    str(int(seed)),
                    str(max(1, int(cpu_threads))),
                ],
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                env=env,
            )
        except subprocess.TimeoutExpired:
            return TabularICLResult(False, "tabicl_v2_subprocess", (), None, (time.perf_counter() - t_start) * 1000.0, 0.0, "timeout")
        if proc.returncode != 0 or not out_p.exists():
            return TabularICLResult(False, "tabicl_v2_subprocess", (), None, 0.0, 0.0, f"rc={proc.returncode}:{proc.stderr[-200:]}")
        data = json.loads(out_p.read_text(encoding="utf-8"))
        probs_raw = data.get("probabilities")
        probs = tuple(tuple(float(v) for v in row) for row in probs_raw) if probs_raw is not None else None
        return TabularICLResult(
            available=True,
            backend="tabicl_v2_subprocess",
            predictions=tuple(data["predictions"]),
            probabilities=probs,
            fit_ms=float(data["fit_ms"]),
            predict_ms=float(data["predict_ms"]),
        )


def fit_openfe_lite_spec(
    X_train: Sequence[Sequence[float]],
    *,
    max_pairs: int = 8,
) -> list[tuple[str, int, int]]:
    """Fit deterministic interaction pair specification strictly on training data."""
    import math

    if not X_train or not X_train[0]:
        return []
    n_rows = len(X_train)
    n_cols = len(X_train[0])
    variances: list[tuple[float, int]] = []
    for j in range(n_cols):
        vals = [float(X_train[i][j]) for i in range(n_rows) if math.isfinite(float(X_train[i][j]))]
        if len(vals) < 2:
            variances.append((0.0, j))
            continue
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        variances.append((var, j))
    variances.sort(key=lambda pair: (-pair[0], pair[1]))
    top_cols = [j for _, j in variances[: min(5, n_cols)]]
    pairs: list[tuple[str, int, int]] = []
    for a_idx in range(len(top_cols)):
        for b_idx in range(a_idx + 1, len(top_cols)):
            ca, cb = top_cols[a_idx], top_cols[b_idx]
            for op in ("mul", "ratio", "diff"):
                if len(pairs) >= max_pairs:
                    break
                pairs.append((op, ca, cb))
            if len(pairs) >= max_pairs:
                break
        if len(pairs) >= max_pairs:
            break
    return pairs


def apply_openfe_lite_spec(
    X: Sequence[Sequence[float]],
    pair_spec: Sequence[tuple[str, int, int]],
    *,
    eps: float = 1e-6,
) -> tuple[list[list[float]], list[str]]:
    """Apply a previously fitted OpenFE-lite pair spec unchanged (zero test-set dependence)."""
    import math

    if not X or not X[0]:
        return [], []
    n_rows = len(X)
    n_cols = len(X[0])
    names = [f"f{ca}_{op}_f{cb}" for op, ca, cb in pair_spec]
    out: list[list[float]] = []
    for i in range(n_rows):
        row = [float(X[i][j]) for j in range(n_cols)]
        for op, ca, cb in pair_spec:
            if not (0 <= ca < n_cols and 0 <= cb < n_cols):
                raise ValueError(f"Interaction pair ({op}, {ca}, {cb}) out of bounds for n_cols={n_cols}")
            va, vb = float(X[i][ca]), float(X[i][cb])
            if not (math.isfinite(va) and math.isfinite(vb)):
                row.append(float("nan"))
            elif op == "mul":
                row.append(va * vb)
            elif op == "diff":
                row.append(va - vb)
            else:
                denom = vb if abs(vb) >= eps else (eps if vb >= 0.0 else -eps)
                row.append(va / denom)
        out.append(row)
    return out, names


def openfe_lite_generate_features(
    X: Sequence[Sequence[float]],
    *,
    max_pairs: int = 8,
    eps: float = 1e-6,
    pair_spec: Sequence[tuple[str, int, int]] | None = None,
) -> tuple[list[list[float]], list[str]]:
    """Deterministic OpenFE-lite interaction generator.

    For train/test splits, fit `pair_spec = fit_openfe_lite_spec(X_train, ...)` on
    training data and pass `pair_spec=pair_spec` (or call `apply_openfe_lite_spec`)
    so test features never depend on test-set variance rankings.
    """
    spec = list(pair_spec) if pair_spec is not None else fit_openfe_lite_spec(X, max_pairs=max_pairs)
    return apply_openfe_lite_spec(X, spec, eps=eps)


__all__ = [
    "DEFAULT_TABICL_PYTHON",
    "TabularICLResult",
    "apply_openfe_lite_spec",
    "fit_openfe_lite_spec",
    "openfe_lite_generate_features",
    "run_tabicl_quarantined",
]
