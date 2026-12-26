"""Stage II & III tests: calibration, drift, symbolic regression, optional providers, ensembles, SDKs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from amde_v8.algorithm_ecosystem import run_voting_ensemble_eval
from amde_v8.calibration import (
    PlattCalibrator,
    brier_score,
    detect_distribution_shift,
    expected_calibration_error,
    log_loss_binary,
    temperature_scale_logits,
)
from amde_v8.capability_registry import CapabilityManifest, build_default_capability_registry
from amde_v8.modalities.optional_providers import (
    from_networkx_graph,
    load_image_pil_features,
    torch_cpu_linear_embedding,
)
from amde_v8.nd_data import NDTensorContract
from amde_v8.nd_engine import ChunkedNDArrayStore
from amde_v8.sdk import register_execution_backend, register_model_provider
from amde_v8.symbolic_regression import discover_symbolic_equation


def test_calibration_and_distribution_shift() -> None:
    probs = [0.1, 0.2, 0.8, 0.9]
    y = [0, 0, 1, 1]
    assert brier_score(probs, y) < 0.05
    assert log_loss_binary(probs, y) < 0.25
    assert expected_calibration_error(probs, y, n_bins=5) < 0.2

    raw_scores = [-3.0, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 3.0]
    outcomes = [0, 0, 0, 0, 1, 1, 1, 1]
    cal = PlattCalibrator(lr=0.2, steps=200).fit(raw_scores, outcomes)
    preds = cal.predict_proba([-2.5, 2.5])
    assert preds[0] < 0.2 and preds[1] > 0.8

    sm = temperature_scale_logits([2.0, 1.0, 0.0], temperature=2.0)
    assert abs(sum(sm) - 1.0) < 1e-12 and sm[0] > sm[1] > sm[2]

    stable = detect_distribution_shift([float(i) for i in range(40)], [float(i) for i in range(40)])
    assert stable["shift_level"] == "STABLE"
    shifted = detect_distribution_shift([0.0] * 20 + [1.0] * 20, [10.0] * 20 + [11.0] * 20)
    assert shifted["shift_level"] == "SEVERE"


def test_symbolic_regression_ast_free_recovers_quadratic() -> None:
    X_tr = [[float(i) * 0.25] for i in range(-8, 8)]
    y_tr = [x[0] * x[0] + x[0] for x in X_tr]
    X_te = [[float(i) * 0.3 + 0.1] for i in range(-6, 7)]
    y_te = [x[0] * x[0] + x[0] for x in X_te]
    res = discover_symbolic_equation(X_tr, y_tr, X_te, y_te, candidates_n=120, seed=42)
    assert res["ast_free_no_eval"] is True
    assert res["heldout_verified"] is True
    assert res["best"]["heldout_r2"] >= 0.99


def test_nd_store_chan_merge_with_nonfinite_values(tmp_path: Path) -> None:
    vals = [1.0, 2.0, float("nan"), 3.0, 4.0, float("inf"), 5.0, 6.0]
    st = ChunkedNDArrayStore(tmp_path / "nd_nf", NDTensorContract("scientific_array", (8,), ("N",), units="m"), chunk_elements=4)
    st.write_stream(vals)
    res = st.compute_streaming_stats(n_hist_bins=4, hist_range=(0.0, 8.0))
    assert res["finite_count"] == 6 and res["nonfinite_count"] == 2
    assert abs(res["mean"] - 3.5) < 1e-12 and res["min"] == 1.0 and res["max"] == 6.0


def test_optional_modality_providers_and_voting_ensemble(tmp_path: Path) -> None:
    if importlib.util.find_spec("PIL") is not None:
        from PIL import Image

        img_p = tmp_path / "sample.png"
        Image.new("RGB", (16, 16), (40, 120, 200)).save(img_p)
        res = load_image_pil_features(img_p)
        assert res.modality == "image_2d" and res.feature_dim > 0

    if importlib.util.find_spec("networkx") is not None:
        import networkx as nx

        nxg = nx.karate_club_graph()
        sg, mapping = from_networkx_graph(nxg)
        assert sg.num_nodes == len(mapping) == 34

    if importlib.util.find_spec("torch") is not None:
        tres = torch_cpu_linear_embedding([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5]], out_dim=4, seed=42)
        assert tres.optional_neural_provider_used is True and len(tres.predictions[0]) == 4

    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.datasets import load_breast_cancer

        X, y = load_breast_cancer(return_X_y=True)
        ens = run_voting_ensemble_eval(["logistic_regression", "random_forest", "extra_trees"], "classification", X[:400], y[:400], X[400:], y[400:])
        assert ens["accuracy"] >= 0.92


def test_model_and_execution_backend_sdks_and_security_audit() -> None:
    class DummyModel:
        manifest = CapabilityManifest("ext.model", "1.0.0", "model", "amde_v8.sdk", ("classification",), ("tabular",), qualification_status="EXPERIMENTAL")
        def load(self, *, device: str = "cpu") -> None:
            return None
        def predict(self, inputs):
            return inputs

    class DummyBackend:
        manifest = CapabilityManifest("ext.backend", "1.0.0", "backend", "amde_v8.sdk", ("optimization",), ("any",), qualification_status="EXPERIMENTAL")
        def is_available(self) -> bool:
            return True
        def execute(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    reg = build_default_capability_registry()
    assert register_model_provider(reg, DummyModel())["kind"] == "model_provider"
    assert register_execution_backend(reg, DummyBackend())["kind"] == "execution_backend"

    # Run deterministic security scanner script via module import
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import security_supply_chain_audit as sec

    root = Path(__file__).resolve().parents[1]
    assert sec.scan_ast_unsafe_calls(root) == []
    assert sec.scan_secrets(root) == []
    # Regression test: Cargo.lock parser fallback works without tomllib (Python 3.10).
    orig_tl = sec._tomllib
    try:
        sec._tomllib = None
        pkgs = sec._parse_cargo_lock_packages('[[package]]\nname = "demo"\nversion = "1.2.3"\n')
        assert pkgs == [{"type": "library", "name": "demo", "version": "1.2.3", "ecosystem": "crates.io"}]
    finally:
        sec._tomllib = orig_tl
