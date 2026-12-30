"""Regression tests for post-V8.0.1 qualification fixes (TD-001 through TD-005)."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine, make_regression
from sklearn.model_selection import train_test_split

from amde_v8.calibration import PlattCalibrator, brier_score, expected_calibration_error, log_loss_binary
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.profiles import PROFILE_SPECS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pyproject() -> dict:
    p = REPO_ROOT / "pyproject.toml"
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(p.read_text(encoding="utf-8"))
    import tomli

    return tomli.loads(p.read_text(encoding="utf-8"))


def test_td001_python_m_amde_v8_help_and_exit_codes() -> None:
    r_help = subprocess.run([sys.executable, "-m", "amde_v8", "--help"], capture_output=True, text=True, timeout=30)
    assert r_help.returncode == 0
    assert "AMDE V8" in r_help.stdout

    r_bad = subprocess.run([sys.executable, "-m", "amde_v8", "--definitely-invalid"], capture_output=True, text=True, timeout=30)
    assert r_bad.returncode == 2

    # Ensure zero eager heavy-ML imports when running info
    r_lazy = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from amde_v8.cli import main; assert main(['info']) == 0; "
            "heavy = [m for m in ('numpy','scipy','sklearn','pandas','torch','lightgbm') if m in sys.modules]; "
            "assert not heavy, f'eager heavy imports: {heavy}'",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_lazy.returncode == 0, r_lazy.stderr


def test_td002_roc_auc_binary_multiclass_single_class_and_regression(tmp_path: Path) -> None:
    # Binary
    Xb, yb = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, random_state=42, stratify=yb)
    rb = AdaptiveDiscoveryEngine(tmp_path / "bin").discover_tabular(
        Xtr, ytr, X_test=Xte, y_test=yte, task="classification", time_budget_s=8.0, seed=42, n_jobs=1
    )
    assert "roc_auc" in rb.test_metrics
    assert isinstance(rb.test_metrics["roc_auc"], float)
    assert 0.5 <= rb.test_metrics["roc_auc"] <= 1.0

    # Single-class test edge case -> must be None, never fabricated
    only_pos = np.where(yte == 1)[0][:10]
    rs = AdaptiveDiscoveryEngine(tmp_path / "single").discover_tabular(
        Xtr, ytr, X_test=Xte[only_pos], y_test=yte[only_pos], task="classification", time_budget_s=8.0, seed=42, n_jobs=1
    )
    assert "roc_auc" in rs.test_metrics
    assert rs.test_metrics["roc_auc"] is None

    # Multiclass OvR macro
    Xw, yw = load_wine(return_X_y=True)
    Xtrw, Xtew, ytrw, ytew = train_test_split(Xw, yw, test_size=0.25, random_state=42, stratify=yw)
    rm = AdaptiveDiscoveryEngine(tmp_path / "multi").discover_tabular(
        Xtrw, ytrw, X_test=Xtew, y_test=ytew, task="classification", time_budget_s=8.0, seed=42, n_jobs=1
    )
    assert "roc_auc" in rm.test_metrics
    assert isinstance(rm.test_metrics["roc_auc"], float)
    assert 0.5 <= rm.test_metrics["roc_auc"] <= 1.0

    # Regression must omit roc_auc
    Xr, yr = make_regression(n_samples=120, n_features=6, noise=2.0, random_state=42)
    Xtrr, Xter, ytrr, yter = train_test_split(Xr, yr, test_size=0.25, random_state=42)
    rr = AdaptiveDiscoveryEngine(tmp_path / "reg").discover_tabular(
        Xtrr, ytrr, X_test=Xter, y_test=yter, task="regression", time_budget_s=8.0, seed=42, n_jobs=1
    )
    assert "roc_auc" not in rr.test_metrics


def test_td003_pipeline_mlp_regressor_target_scaling_and_diagnostics() -> None:
    import pytest
    from sklearn.neural_network import MLPRegressor
    from amde.core.contracts import FidelityLevel
    from amde.evaluation.pipeline import StandardEvaluationPipeline

    ev = StandardEvaluationPipeline(metric="neg_rmse", task_type="regression")
    fid = FidelityLevel(rung_id=1, name="full", subsample_ratio=1.0, max_iterations=200, cost_multiplier=1.0)
    spec = {
        "family": "mlp",
        "hidden_widths": (64, 32),
        "activation": "relu",
        "optimizer": "sgd_momentum",
        "learning_rate": 0.01,
        "weight_decay": 1e-4,
    }
    Xs, ys = make_regression(n_samples=800, n_features=30, n_informative=8, noise=35, random_state=7)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.25, random_state=42)

    # Confirm raw unwrapped MLPRegressor reproduces the original V8.0.1 non-finite failure
    bare = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="sgd",
        momentum=0.9,
        nesterovs_momentum=True,
        learning_rate_init=0.01,
        alpha=1e-4,
        max_iter=200,
        random_state=42,
        early_stopping=False,
    )
    with pytest.raises(ValueError, match="non-finite parameter weights"):
        bare.fit(Xtr, ytr)

    # Patched pipeline wraps MLPRegressor in TransformedTargetRegressor(StandardScaler())
    model = ev._build_model(spec, fid, seed=42, n_samples=len(Xtr), n_features=Xtr.shape[1])
    model.fit(Xtr, ytr)
    pred = np.asarray(model.predict(Xte), dtype=np.float64)
    assert np.all(np.isfinite(pred))
    # Verify original target scale preserved (inverse_transform active)
    assert abs(float(np.mean(pred)) - float(np.mean(ytr))) < float(np.std(ytr))
    assert float(np.std(pred)) > 0.2 * float(np.std(ytr))
    assert ev._estimate_param_count(model) > 100
    assert hasattr(getattr(model, "regressor_", model), "n_iter_")

    # Constant-target edge case must remain finite and centered around the target constant
    # (stochastic SGD MLP initialization causes tiny residual noise around 0 -> mean=42.5).
    y_const = np.full(len(Xtr), 42.5, dtype=np.float64)
    m_const = ev._build_model(spec, fid, seed=42, n_samples=len(Xtr), n_features=Xtr.shape[1])
    m_const.fit(Xtr, y_const)
    p_const = np.asarray(m_const.predict(Xte), dtype=np.float64)
    assert np.all(np.isfinite(p_const))
    assert np.allclose(p_const, 42.5, atol=1.0)


def test_td004_profiles_optional_deps_match_pyproject() -> None:
    opt = _load_pyproject()["project"]["optional-dependencies"]
    for spec in PROFILE_SPECS.values():
        assert list(spec.optional_deps) == list(opt[spec.extra_name]), (
            f"{spec.extra_name}: profiles.py={spec.optional_deps} != pyproject={opt[spec.extra_name]}"
        )


def test_td005_platt_calibrator_docstring_and_logit_contract() -> None:
    doc = PlattCalibrator.__doc__ or ""
    assert "logit" in doc.lower()
    assert "raw probabilities" in doc.lower()

    rng = np.random.default_rng(13)
    z = rng.normal(0.0, 1.5, size=300)
    y = (rng.random(300) < (1.0 / (1.0 + np.exp(-z)))).astype(int)
    p_over = np.clip(1.0 / (1.0 + np.exp(-3.5 * z)), 1e-4, 1.0 - 1e-4)
    logits = [math.log(float(p) / (1.0 - float(p))) for p in p_over]

    cal = PlattCalibrator().fit(logits[:180], y[:180].tolist())
    p_cal = cal.predict_proba(logits[180:])
    assert brier_score(p_cal, y[180:].tolist()) < brier_score(p_over[180:].tolist(), y[180:].tolist())
    assert log_loss_binary(p_cal, y[180:].tolist()) < log_loss_binary(p_over[180:].tolist(), y[180:].tolist())
    assert expected_calibration_error(p_cal, y[180:].tolist()) <= expected_calibration_error(p_over[180:].tolist(), y[180:].tolist())
