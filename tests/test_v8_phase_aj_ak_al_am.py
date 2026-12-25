"""Phase AJ, AK, AL, AM tests: primitives, adaptive compute, algorithms, diagnosis, causal, SDK, CLI."""

from __future__ import annotations

import json
from pathlib import Path

from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v8.adaptive_compute import CancellationToken, plan_adaptive_compute, probe_os_hard_limit_capability
from amde_v8.algorithm_ecosystem import (
    list_algorithm_families,
    pareto_frontier,
    run_derivative_free_optimizer,
    run_gradient_optimizer,
    run_supervised_eval,
    run_unsupervised_eval,
    successive_halving,
)
from amde_v8.capability_registry import CapabilityManifest, build_default_capability_registry
from amde_v8.cli import main as v8_main
from amde_v8.failure_diagnosis import (
    CausalQueryContract,
    FailureDiagnosisEngine,
    FailureSignature,
    correlation_warning,
    estimate_linear_ate_with_backdoor,
)
from amde_v8.primitive_library import compose_primitives, list_primitives, verify_and_promote_composition
from amde_v8.sdk import register_algorithm_provider, register_modality_provider, validate_sdk_manifest


def test_primitive_library_simplification_and_heldout_gate() -> None:
    assert len(list_primitives()) >= 7
    comp = compose_primitives("c-clip", ["clip_10", "clip_10", "tanh_safe"])
    assert comp.simplified_steps == ("clip_10", "tanh_safe")
    rep = verify_and_promote_composition(comp, [-100.0, 0.0, 0.5, 100.0], independent_check_fn=lambda x, y: -1.0 <= y <= 1.0)
    assert rep["promotion_status"] == "VERIFIED"
    assert rep["rewrite_saved_steps"] == 1

    vcomp = compose_primitives("c-norm", ["l2_normalize", "l2_normalize"])
    assert vcomp.simplified_steps == ("l2_normalize",)
    vrep = verify_and_promote_composition(vcomp, [[3.0, 4.0], [0.0, 0.0]])
    assert vrep["promotion_status"] == "VERIFIED"


def test_adaptive_compute_and_algorithm_ecosystem() -> None:
    tok = CancellationToken(deadline_s=5.0)
    assert tok.is_cancelled() is False
    tok.cancel()
    assert tok.is_cancelled() is True
    plan = plan_adaptive_compute(max_threads=2, allow_gpu=False)
    assert plan.selected_device == "cpu" and plan.max_threads <= 2
    assert isinstance(probe_os_hard_limit_capability()["memory_limit_enforced"], bool)

    fams = list_algorithm_families()
    assert len(fams["supervised_classification"]["algorithms"]) >= 12
    assert len(fams["optimizers_stdlib"]["gradient"]) >= 8

    # Sphere f(x) = sum(x_i^2), grad = 2*x
    obj = lambda x: sum(v * v for v in x)  # noqa: E731
    grad = lambda x: [2.0 * v for v in x]  # noqa: E731
    for m in ("sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw", "amsgrad", "coordinate_descent"):
        res = run_gradient_optimizer(m, grad, obj, [2.0, -2.0], steps=40, lr=0.15)
        assert res["final_value"] < obj([2.0, -2.0])
    for m in ("random_search", "pattern_search", "differential_evolution", "evolution_strategy", "particle_swarm"):
        res = run_derivative_free_optimizer(m, obj, [(-3.0, 3.0), (-3.0, 3.0)], budget=80, seed=42)
        assert res["final_value"] < 2.0

    sh = successive_halving(["a", "b", "c", "d"], lambda cid, r: {"a": 0.9, "b": 0.7, "c": 0.4, "d": 0.2}[cid] + 0.01 * r)
    assert sh[-1]["results"][0]["id"] == "a"
    pf = pareto_frontier([{"id": "1", "a": 1, "b": 2}, {"id": "2", "a": 2, "b": 3}, {"id": "3", "a": 2, "b": 1}], ("a", "b"))
    assert {p["id"] for p in pf} == {"1", "3"}

    # Real sklearn + unsupervised check
    from sklearn.datasets import load_breast_cancer, make_blobs

    X, y = load_breast_cancer(return_X_y=True)
    r_clf = run_supervised_eval("logistic_regression", "classification", X[:400], y[:400], X[400:], y[400:])
    assert r_clf["accuracy"] >= 0.9
    Xb, _ = make_blobs(n_samples=60, centers=3, random_state=42)
    r_km = run_unsupervised_eval("kmeans", Xb, n_clusters=3)
    assert r_km["silhouette"] > 0.5
    r_if = run_unsupervised_eval("isolation_forest", Xb)
    assert r_if["kind"] == "anomaly_detection"


def test_failure_diagnosis_and_causal_contracts() -> None:
    pkg = Path(__file__).resolve().parents[1] / "vendor" / "agkti_eng_pkg_v1.1.0"
    kc = AgktiKnowledgeClient(pkg) if pkg.is_dir() else None
    eng = FailureDiagnosisEngine(agkti_client=kc)
    d1 = eng.diagnose(FailureSignature("TimeoutError", "taskkill hang on child process", "amde_v75.sandbox"))
    d2 = eng.diagnose(FailureSignature("TimeoutError", "taskkill hang on child process", "amde_v75.sandbox"))
    assert d2["recurrence_count"] == 2
    if kc is not None:
        assert d1["agkti_failure_modes"]

    # Causal refusal when unobserved confounders possible
    c_bad = CausalQueryContract("X", "Y", ("Z",), (("Z", "X"), ("Z", "Y"), ("X", "Y")), ("linearity",), unobserved_confounders_possible=True)
    ref = estimate_linear_ate_with_backdoor(c_bad, [])
    assert ref["causal_claim_allowed"] is False and ref["status"] == "UNIDENTIFIED_OBSERVATIONAL_ONLY"

    # Missing backdoor confounder refused
    c_miss = CausalQueryContract("X", "Y", (), (("Z", "X"), ("Z", "Y"), ("X", "Y")), ("no_unobserved_confounding",), unobserved_confounders_possible=False)
    ref2 = estimate_linear_ate_with_backdoor(c_miss, [])
    assert ref2["status"] == "UNIDENTIFIED_MISSING_BACKDOOR_ADJUSTMENT" and ref2["missing_confounders"] == ["Z"]

    # Identified linear backdoor ATE recovery (true ATE = 2.0, confounder Z = 3.0)
    rows = [{"Z": float(i % 5), "X": float(i % 5) + float(i % 3), "Y": 2.0 * (float(i % 5) + float(i % 3)) + 3.0 * float(i % 5) + 1.0} for i in range(30)]
    c_ok = CausalQueryContract("X", "Y", ("Z",), (("Z", "X"), ("Z", "Y"), ("X", "Y")), ("no_unobserved_confounding", "linear_scm"), unobserved_confounders_possible=False)
    est = estimate_linear_ate_with_backdoor(c_ok, rows)
    assert est["causal_claim_allowed"] is True and abs(est["ate_estimate"] - 2.0) < 1e-4
    assert correlation_warning([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])["causal"] is False


def test_sdk_extension_and_new_cli_commands(capsys) -> None:
    class DummyAlgo:
        manifest = CapabilityManifest(
            capability_id="ext.dummy_algo",
            version="0.1.0",
            subsystem="external",
            entrypoint_module="amde_v8.sdk",
            supported_tasks=("classification",),
            supported_modalities=("tabular",),
            required_profile="classic",
            qualification_status="EXPERIMENTAL",
        )

        def fit_and_score(self, X_train, y_train, X_test, y_test, *, seed: int = 42):
            return {"accuracy": 0.5}

    class DummyMod:
        manifest = CapabilityManifest(
            capability_id="ext.dummy_mod",
            version="0.1.0",
            subsystem="external",
            entrypoint_module="amde_v8.sdk",
            supported_tasks=("text",),
            supported_modalities=("text",),
            required_profile="full",
            qualification_status="EXPERIMENTAL",
        )

        def run(self, data, *, task: str, config=None):
            return {"ok": True}

    reg = build_default_capability_registry()
    assert register_algorithm_provider(reg, DummyAlgo())["registered"] == "ext.dummy_algo"
    assert register_modality_provider(reg, DummyMod())["registered"] == "ext.dummy_mod"
    man = validate_sdk_manifest({
        "capability_id": "ext.json_algo",
        "version": "1.0.0",
        "subsystem": "external",
        "entrypoint_module": "amde_v8.sdk",
        "supported_tasks": ["regression"],
        "supported_modalities": ["tabular"],
    })
    assert man.capability_id == "ext.json_algo"

    for argv in (
        ["capabilities", "--profile", "classic"],
        ["task-plan", "--modality", "time_series", "--hint", "forecasting"],
        ["primitives", "--compose", "clip_10,clip_10,tanh_safe"],
        ["compute-plan"],
        ["sdk-validate", "--spec", json.dumps({"capability_id": "x", "version": "1", "subsystem": "s", "entrypoint_module": "amde_v8.sdk", "supported_tasks": ["text"], "supported_modalities": ["text"]})],
    ):
        assert v8_main(argv) == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, dict)
