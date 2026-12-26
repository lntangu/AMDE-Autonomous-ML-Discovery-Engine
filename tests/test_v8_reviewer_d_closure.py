"""Regression tests closing Reviewer D HIGH, MEDIUM, and LOW findings."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from amde_v75.core import ValidationError
from amde_v8.algorithm_ecosystem import run_gradient_optimizer
from amde_v8.artifact_signing import generate_ed25519_keypair, sign_artifact_bytes, verify_artifact_signature
from amde_v8.capability_registry import CapabilityManifest
from amde_v8.failure_diagnosis import CausalQueryContract, correlation_warning, estimate_linear_ate_with_backdoor
from amde_v8.kaggle_readiness import write_validated_submission_csv
from amde_v8.nd_data import NDTensorContract, StreamingMeanVariance
from amde_v8.nd_engine import ChunkedNDArrayStore
from amde_v8.primitive_library import compose_primitives
from amde_v8.scientific import Hypothesis, IndependentScientificVerifier
from amde_v8.sdk import validate_sdk_manifest
from amde_v8.symbolic_regression import discover_symbolic_equation
from amde_v8.unified_bridge import _verify_agkti_pin
from amde_v8.voi import ExperimentCandidateVOI, ValueOfInformationEngine, assess_calibration, compute_ece
from amde_v8.world_model import WorldModelEngine
from amde_v75.data import ArtifactRegistry


def test_nd_engine_path_traversal_checkpoint_and_overflow(tmp_path: Path) -> None:
    c = NDTensorContract("scientific_array", (4,), ("N",), units="m")
    st = ChunkedNDArrayStore(tmp_path / "nd", c, chunk_elements=2)
    st.append_chunk([1e308, 1e308])
    st.append_chunk([1e308, 1e308])
    ck = tmp_path / "ck.json"
    res = st.compute_streaming_stats(checkpoint_path=ck, n_hist_bins=4, hist_range=(0.0, 1e-300))
    assert res["complete"] is True
    saved = json.loads(ck.read_text(encoding="utf-8"))
    assert saved["smv"]["last_offset"] == 4

    # Corrupt next_chunk=-1 rejected
    saved["next_chunk"] = -1
    ck.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValidationError):
        st.compute_streaming_stats(checkpoint_path=ck, n_hist_bins=4, hist_range=(0.0, 1e-300))

    # Path traversal in manifest.json rejected
    mp = tmp_path / "nd" / "manifest.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["chunks"][0]["path"] = "../../etc/passwd"
    mp.write_text(json.dumps(man), encoding="utf-8")
    st2 = ChunkedNDArrayStore(tmp_path / "nd", c, chunk_elements=2)
    with pytest.raises(ValidationError, match="traversal"):
        st2.read_chunk(0)

    # Atomic StreamingMeanVariance.update_chunk on interior NaN
    smv = StreamingMeanVariance()
    with pytest.raises(ValidationError):
        smv.update_chunk(0, [1.0, 2.0, float("nan"), 4.0])
    assert smv.count == 0 and smv.last_offset == 0


def test_causal_backdoor_dsep_and_correlation_overflow() -> None:
    # Mediator adjustment rejected
    med = CausalQueryContract("T", "Y", ("M",), (("T", "M"), ("M", "Y")), ("a",), unobserved_confounders_possible=False)
    assert med.check_identifiability()["identifiable"] is False
    # M-bias collider opening rejected
    mbias = CausalQueryContract("T", "Y", ("C",), (("U1", "T"), ("U1", "C"), ("U2", "C"), ("U2", "Y")), ("a",), unobserved_confounders_possible=False)
    assert mbias.check_identifiability()["identifiable"] is False
    # Cycle and self-effect rejected
    cyc = CausalQueryContract("T", "Y", (), (("T", "Y"), ("Y", "T")), ("a",), unobserved_confounders_possible=False)
    with pytest.raises(ValidationError, match="Cyclic"):
        cyc.check_identifiability()
    with pytest.raises(ValidationError, match="distinct"):
        CausalQueryContract("T", "T", (), (("T", "Y"),), ("a",), unobserved_confounders_possible=False).check_identifiability()
    # NaN rows rejected and covariate named "1" does not collide with intercept
    ok_c = CausalQueryContract("T", "Y", ("1",), (("1", "T"), ("1", "Y"), ("T", "Y")), ("a",), unobserved_confounders_possible=False)
    rows_nan = [{"T": float(i), "1": float(i % 3), "Y": 2.0 * i + (i % 3)} for i in range(12)]
    rows_nan[0]["T"] = float("nan")
    with pytest.raises(ValidationError):
        estimate_linear_ate_with_backdoor(ok_c, rows_nan)
    rows_ok = [{"T": float(i), "1": float(i % 3), "Y": 2.0 * i + 3.0 * (i % 3) + 5.0} for i in range(20)]
    est = estimate_linear_ate_with_backdoor(ok_c, rows_ok)
    assert est["causal_claim_allowed"] is True and abs(est["ate_estimate"] - 2.0) < 1e-4
    # Correlation overflow & empty guard
    with pytest.raises(ValidationError):
        correlation_warning([], [])
    assert abs(correlation_warning([1e200, -1e200], [1e200, -1e200])["pearson_r"] - 1.0) < 1e-6


def test_artifact_signing_rejects_ed448_and_bad_size() -> None:
    cryptography = pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed448

    _ = cryptography
    priv448 = ed448.Ed448PrivateKey.generate()
    priv448_pem = priv448.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    pub448_pem = priv448.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    with pytest.raises(TypeError, match="Ed25519"):
        sign_artifact_bytes(b"hello", priv448_pem, key_id="k1", artifact_name="a")

    priv25519, pub25519 = generate_ed25519_keypair()
    env = sign_artifact_bytes(b"hello", priv25519, key_id="k1", artifact_name="a|b")
    assert verify_artifact_signature(b"hello", env, pub25519)["verified"] is True
    assert verify_artifact_signature(b"hello", env, pub448_pem)["signing_status"] == "SIGNATURE_ALGORITHM_MISMATCH"
    bad_size = {**env, "size_bytes": 999}
    assert verify_artifact_signature(b"hello", bad_size, pub25519)["signing_status"] == "CONTENT_SIZE_MISMATCH"


def test_scientific_verifier_fail_closed_and_voi_guards(tmp_path: Path) -> None:
    reg = ArtifactRegistry(tmp_path / "cas")
    dig = reg.put_bytes(json.dumps({"hypothesis_id": "H1", "candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [0.0], "seeds": [42]}).encode("utf-8"))
    ver = IndependentScientificVerifier(reg)
    from amde_v8.algo_discovery import _default_landscapes
    _, hls = _default_landscapes()
    hyp = Hypothesis(
        hypothesis_id="H1",
        statement="custom hypothesis test",
        supporting_evidence=[],
        contradicting_evidence=[],
        assumptions=["a"],
        confidence="LOW",
        falsifiable_prediction="mean delta >= 100",
        proposed_experiments=[{"candidate": "sgd_base"}],
        success_criteria={"min_mean_delta": 100.0},
        failure_criteria={"max_mean_delta": 1.0},
    )
    rep = ver.verify_and_evaluate(hyp, dig, seeds=[42], landscapes=hls)
    assert rep["verdict"] != "VERIFIED"

    with pytest.raises(ValidationError):
        compute_ece([float("nan")] * 10, [1] * 10)
    with pytest.raises(ValidationError):
        assess_calibration([2.0] * 10, [0] * 10)
    with pytest.raises(ValidationError):
        assess_calibration([0.5] * 10, [True] * 10)
    with pytest.raises(ValidationError):
        ValueOfInformationEngine(max_threads=1).select_next(
            [ExperimentCandidateVOI("e1", "h1", "p1", 0.5, True, float("nan"), 1.0, 10.0, required_threads=-5)],
            remaining_budget_ms=100.0,
        )


def test_sdk_capability_registry_and_bridge_and_misc_guards(tmp_path: Path) -> None:
    base = {
        "capability_id": "ext.bad",
        "version": "1.0.0",
        "subsystem": "ext",
        "entrypoint_module": "amde_v8.sdk",
        "supported_tasks": ["classification"],
        "supported_modalities": ["tabular"],
    }
    with pytest.raises(ValidationError):
        validate_sdk_manifest({**base, "verification_status": "VERIFIED", "qualification_status": "QUALIFIED", "evidence_refs": []})
    with pytest.raises(ValidationError):
        validate_sdk_manifest({**base, "estimated_memory_mb": float("nan")})
    with pytest.raises(ValidationError):
        validate_sdk_manifest({**base, "requires_gpu": "false"})
    with pytest.raises(ValidationError):
        validate_sdk_manifest({**base, "supported_tasks": "tabular"})
    with pytest.raises(ValidationError):
        CapabilityManifest(capability_id="x", version="1", subsystem="s", entrypoint_module="m", supported_tasks=("classification",), supported_modalities=("tabular",), qualification_status="QUALIFIED", evidence_refs=()).validate()

    # Missing pin file must fail closed!
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    assert _verify_agkti_pin(pkg_dir, tmp_path / "missing_pin.json")["verified"] is False

    # Atomic CSV write preserves existing valid file on NaN failure
    csv_p = tmp_path / "sub.csv"
    csv_p.write_text("id,pred\n1,0.5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        write_validated_submission_csv(csv_p, id_col="id", ids=["1", "2"], pred_col="pred", preds=[0.1, float("nan")])
    assert csv_p.read_text(encoding="utf-8") == "id,pred\n1,0.5\n"

    # Overflow-safe primitive_library l2_normalize
    out_v = compose_primitives("c1", ["l2_normalize"]).evaluate_vector([1e200, 1e200])
    assert abs(out_v[0] - 0.70710678) < 1e-6

    # run_gradient_optimizer validates method even when steps=0, and beta1=1.0
    with pytest.raises(ValidationError):
        run_gradient_optimizer("NOPE", lambda x: x, lambda x: 0.0, [1.0], steps=0)
    with pytest.raises(ValidationError):
        run_gradient_optimizer("adam", lambda x: x, lambda x: 0.0, [1.0], beta1=1.0)

    # symbolic regression respects candidates_n bound
    X_sr = [[float(i + j) for j in range(12)] for i in range(10)]
    y_sr = [row[0] for row in X_sr]
    sr = discover_symbolic_equation(X_sr, y_sr, X_sr, y_sr, candidates_n=5, seed=1)
    assert sr["candidates_evaluated"] <= 5

    # profiles.py must NOT eagerly import amde_v75.adapters
    chk = subprocess.run(
        [sys.executable, "-c", "import sys; from amde_v8.profiles import inspect_profile; inspect_profile('aim'); assert 'amde_v75.adapters' not in sys.modules"],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True, text=True, check=False,
    )
    assert chk.returncode == 0, chk.stderr

    # WorldModelEngine ignores bool in predict_outcome
    with WorldModelEngine(tmp_path / "wm2") as wm:
        wm.create_entity("alg1", "Algorithm", {}, validity_state="PROPOSED", evidence_refs=["e1"], provenance={"s": "t"})
        wm.record_observation("alg1", {"score": True}, provenance={"s": "e2"})
        assert wm.predict_outcome({"algorithm_id": "alg1"}, {})["sample_count"] == 0

    # Wave 5 backlog closures: successive_halving eta/min_resource, task_intelligence max_memory_mb & empty frontier
    from amde_v8.algorithm_ecosystem import successive_halving
    from amde_v8.failure_frontier import FailureFrontierStore
    from amde_v8.task_contract import ConstraintSpec
    from amde_v8.task_intelligence import inspect_and_plan_task

    with pytest.raises(ValidationError):
        successive_halving(["a", "b"], lambda c, r: 0.5, eta=1)
    with pytest.raises(ValidationError):
        successive_halving(["a", "b"], lambda c, r: 0.5, min_resource=0)
    empty_ff = FailureFrontierStore()
    plan = inspect_and_plan_task(
        task_id="t1",
        rows=[{"x": float(i), "y": i % 2} for i in range(20)],
        target="y",
        task_hint="classification",
        constraints=ConstraintSpec(max_memory_mb=0.01),
        frontier=empty_ff,
    )
    assert plan.status == "BLOCKED_RESOURCE" and len(empty_ff.entries) == 0
