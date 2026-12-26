"""20-case A#3 Independent Replay & Truthful Verification Regression Matrix.

Covers every required contract across all 4 orchestrators:
1. Valid replay (DiscoveryPipeline, AdaptiveDiscoveryEngine tabular+multimodal,
   ClosedLoopDomainDiscoveryController, IndependentVerificationAuthority on DiverseTaskSpec)
2. Modified spec (spec_sha256 mismatch)
3. Changed input hash
4. Changed preprocessing
5. Changed split
6. Changed seed
7. Changed budget
8. Changed adapter version
9. Missing replay evidence (bare bool(True) -> EVALUATED_UNVERIFIED, never VERIFIED)
10. Forged worker success (poisoned CAS cache hit on UnifiedDiscoveryEngine)
11. Advisory WM approval without verifier
12. Verifier exception -> ERROR
13. Replay mismatch outside tolerance -> REJECTED
14. Cache contamination across diverse landscape task
15. Restart / recovery faithfulness
16. Duplicate candidate & receipt transplant rejection
17. Concurrent replay determinism
18. Nondeterministic tolerance policy boundaries
19. Invalid / incomplete spec & illegal status transitions
20. Cross-orchestrator receipt compatibility (AIM ULTRA -> V8 VerificationReceipt)
+ Non-reconstructible custom diverse landscape -> EVALUATED_UNVERIFIED (never dummy quadratic)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split

from amde_v75.core import ValidationError, strict_json_dumps
from amde_v75.data import ArtifactRegistry, sha256_bytes
from amde_v8.aim_integration import (
    CallableDomainAdapter,
    ClosedLoopDomainDiscoveryController,
    DiscoveryCandidate,
    DiscoveryEvalResult,
    make_replay_verified_receipt,
)
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.pipeline import DiscoveryPipeline
from amde_v8.replay_contract import (
    TaskReplaySpec,
    TolerancePolicy,
    TruthfulVerificationStatus,
    VerificationReceipt,
    canonical_digest_sha256,
    compare_metric_with_tolerance,
    default_environment_fingerprint,
    make_verification_receipt,
    resolve_truthful_status,
    validate_status_transition,
)
from amde_v8.verifier import ReplayIndependentVerifier


def _base_spec(**overrides: Any) -> TaskReplaySpec:
    kwargs: dict[str, Any] = {
        "orchestrator_id": "test_orchestrator",
        "task_id": "task-1",
        "objective": "classification:accuracy",
        "adapter_id": "adapter-a",
        "adapter_version": "1.0.0",
        "input_digest_sha256": "a" * 64,
        "preprocessing_spec": {"kind": "StandardScaler"},
        "split_spec": {"method": "GroupKFold", "cv_folds": 3},
        "seed": 42,
        "resource_budget": {"max_evaluations": 4, "max_threads": 1},
        "search_space": {"family": "logistic_regression"},
        "constraints": {"zero_duplicate_leakage": True},
        "environment_fingerprint": {"python_version": "3.14.0", "platform": "Linux"},
        "output_contract": {"metric_id": "accuracy", "direction": "maximize"},
        "tolerance_policy": TolerancePolicy(mode="deterministic_fp", abs_tol=1e-12, rel_tol=0.0),
    }
    kwargs.update(overrides)
    return TaskReplaySpec(**kwargs)


def _valid_receipt(spec: TaskReplaySpec, *, cand_id: str = "c1", cand_digest: str | None = None, score: float = 0.9) -> VerificationReceipt:
    cd = cand_digest or canonical_digest_sha256({"candidate_id": cand_id})
    return make_verification_receipt(
        receipt_id=f"r:{cand_id}",
        spec=spec,
        candidate_id=cand_id,
        candidate_digest_sha256=cd,
        verifier_id="independent-verifier",
        verifier_version="1.0.0",
        verdict="VERIFIED",
        reported_metric=score,
        replayed_metric=score,
        abs_diff=0.0,
        within_tolerance=True,
        checks=[{"check": "replay", "ok": True}],
        reason="verified",
        source_role="VERIFIER",
        isolated_replay=True,
    )


def _small_clf() -> tuple[list[list[float]], list[int], list[str]]:
    X, y = load_iris(return_X_y=True)
    X0, X1 = X[y == 0][:20], X[y == 1][:20]
    rows = [list(map(float, r)) for pair in zip(X0, X1, strict=True) for r in pair]
    labels = [v for _ in range(20) for v in (0, 1)]
    return rows, labels, [f"f{i}" for i in range(X.shape[1])]


# 1. Valid replay across DiscoveryPipeline, AdaptiveDiscoveryEngine (tabular + multimodal)
def test_a3_01_valid_replay_v8_orchestrators(tmp_path: Path) -> None:
    X_rows, y, cols = _small_clf()
    pipe = DiscoveryPipeline(tmp_path / "pipe")
    rep = pipe.run(X_rows, y, cols, run_id="a3-pipe", cv_folds=3, seed=42, budget=2)
    assert rep.status == "VERIFIED"
    assert rep.verification_receipt is not None
    rec = VerificationReceipt.from_dict(rep.verification_receipt)
    ok, msg = rec.verify_integrity()
    assert ok, msg
    assert rec.verdict == "VERIFIED" and rec.artifact_digest_sha256 == rep.winner_artifact_sha256

    Xb, yb = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, stratify=yb, random_state=7)
    eng = AdaptiveDiscoveryEngine(tmp_path / "ade")
    arep = eng.discover_tabular(Xtr, ytr, X_test=Xte, y_test=yte, task="classification", run_id="a3-ade", seed=7)
    assert arep.verification_status == "VERIFIED"
    assert arep.verification_receipt is not None
    arec = VerificationReceipt.from_dict(arep.verification_receipt)
    ok_a, msg_a = arec.verify_integrity()
    assert ok_a, msg_a

    # Multimodal replay receipt
    rng = np.random.default_rng(1)
    y_m = [i % 2 for i in range(20)]
    c = np.eye(2, 4)
    m1 = [(c[v] + rng.normal(0, 0.1, 4)).tolist() for v in y_m]
    m2 = [(c[v] + rng.normal(0, 0.1, 4)).tolist() for v in y_m]
    mrep = eng.discover_multimodal({"img": m1, "txt": m2}, y_m, {"img": m1[:8], "txt": m2[:8]}, y_m[:8], run_id="a3-mm", seed=1)
    assert mrep.verification_status == "VERIFIED"
    assert mrep.verification_receipt is not None
    assert VerificationReceipt.from_dict(mrep.verification_receipt).verify_integrity()[0] is True


# 2-8. Spec tampering: modified spec, input hash, preprocessing, split, seed, budget, adapter version
@pytest.mark.parametrize(
    "field_override",
    [
        {"task_id": "task-modified"},  # 2: modified spec
        {"input_digest_sha256": "b" * 64},  # 3: changed input hash
        {"preprocessing_spec": {"kind": "RobustScaler"}},  # 4: changed preprocessing
        {"split_spec": {"method": "GroupKFold", "cv_folds": 5}},  # 5: changed split
        {"seed": 99},  # 6: changed seed
        {"resource_budget": {"max_evaluations": 10, "max_threads": 1}},  # 7: changed budget
        {"adapter_version": "2.0.0"},  # 8: changed adapter version
    ],
)
def test_a3_02_to_08_spec_binding_rejects_any_mutation(field_override: dict[str, Any]) -> None:
    orig_spec = _base_spec()
    receipt = _valid_receipt(orig_spec)
    mutated_spec = _base_spec(**field_override)
    assert orig_spec.spec_sha256() != mutated_spec.spec_sha256()
    ok, msg = receipt.verify_integrity(mutated_spec)
    assert not ok and msg == "spec_sha256_mismatch"
    st, _ = resolve_truthful_status(eval_ok=True, receipt=receipt, expected_spec=mutated_spec)
    assert st == TruthfulVerificationStatus.REJECTED


def test_a3_03_05_06_verifier_rejects_input_split_seed_mismatch(tmp_path: Path) -> None:
    X_rows, y, cols = _small_clf()
    reg = ArtifactRegistry(tmp_path / "cas")
    cand = {"candidate_id": "lr1", "family": "logistic_regression", "params": {"C": 1.0}}
    payload = {"candidate": cand, "cv_score": 1.0, "cv_std": 0.0, "feature_columns": cols}
    art_sha = reg.put_bytes(strict_json_dumps(payload).encode("utf-8"))
    ver = ReplayIndependentVerifier(reg)
    ds_sha = sha256_bytes(strict_json_dumps({"X": X_rows, "y": y, "cols": cols}).encode("utf-8"))
    good_spec = _base_spec(
        orchestrator_id="discovery_pipeline",
        input_digest_sha256=ds_sha,
        preprocessing_spec={"kind": "StandardScaler"},
        split_spec={"method": "GroupKFold", "cv_folds": 3},
        search_space={"family": "logistic_regression", "params": {"C": 1.0}},
        environment_fingerprint=default_environment_fingerprint(),
        output_contract={"metric_id": "accuracy", "direction": "maximize"},
        seed=42,
    )

    # Altered input digest in spec
    bad_inp_spec = _base_spec(
        orchestrator_id="discovery_pipeline",
        input_digest_sha256="c" * 64,
        environment_fingerprint=default_environment_fingerprint(),
        seed=42,
    )
    r_inp = ver.verify(art_sha, {"X_rows": X_rows, "y": y, "feature_columns": cols, "cv_folds": 3, "seed": 42, "replay_spec": bad_inp_spec})
    assert r_inp["verdict"] == "REJECTED" and r_inp["reason"] == "input_digest_mismatch"

    # Altered split cv_folds
    r_spl = ver.verify(art_sha, {"X_rows": X_rows, "y": y, "feature_columns": cols, "cv_folds": 4, "seed": 42, "replay_spec": good_spec})
    assert r_spl["verdict"] == "REJECTED" and "split_cv_folds" in r_spl["reason"]

    # Altered seed & bool seed
    r_seed = ver.verify(art_sha, {"X_rows": X_rows, "y": y, "feature_columns": cols, "cv_folds": 3, "seed": 7, "replay_spec": good_spec})
    assert r_seed["verdict"] == "REJECTED" and "seed_mismatch" in r_seed["reason"]
    r_bool_seed = ver.verify(art_sha, {"X_rows": X_rows, "y": y, "feature_columns": cols, "cv_folds": 3, "seed": True, "replay_spec": good_spec})
    assert r_bool_seed["verdict"] == "REJECTED" and "bool" in r_bool_seed["reason"]


# 9. Missing replay evidence (bare bool(True) NEVER yields VERIFIED)
def test_a3_09_missing_replay_evidence_never_verified(tmp_path: Path) -> None:
    st, rsn = resolve_truthful_status(eval_ok=True, receipt=None)
    assert st == TruthfulVerificationStatus.EVALUATED_UNVERIFIED
    assert "missing" in rsn

    with ClosedLoopDomainDiscoveryController(tmp_path / "ws_bare") as ctrl:
        ad = CallableDomainAdapter(
            "bare_dom",
            lambda _h: [DiscoveryCandidate("c1", "bare bool verifier", {"s": 0.99})],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.99, 1.0),
            verify_fn=lambda _c, _r: True,  # bare bool without receipt!
            conditions_tag="k1",
        )
        rep = ctrl.run(ad, run_id="bare1", max_evaluations=1)
        assert rep["outcomes"][0]["status"] == "EVALUATED_UNVERIFIED"
        assert rep["outcomes"][0]["verified"] is False
        assert rep["best_candidate"] is None
        assert ctrl.wm.get_entity("cand:bare_dom:c1") is None


# 10 & 14. Forged worker success / poisoned CAS cache caught by isolated eval_landscape replay
def test_a3_10_14_forged_worker_and_cache_contamination_diverse_task(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    from amde.aim_ultra.cas_cache import CacheStatus, ExecutionMode, bind_execution_mode
    from amde.aim_ultra.challenger import DiverseChallengerEnv, DiverseTaskSpec
    from amde.aim_ultra.contracts import SplitRole, VerificationDecision, VerificationPolicy
    from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
    from amde.aim_ultra.ir import make_momentum_program

    env = DiverseChallengerEnv()
    # Grab a non-quadratic Rosenbrock or anisotropic_coupled task
    _, task = env.emit_task({}, seed=31, split_role=SplitRole.TRAIN, family="rosenbrock_nonconvex")
    assert isinstance(task, DiverseTaskSpec) and task.landscape_kind == "rosenbrock_nonconvex"
    prog = make_momentum_program(beta=0.6)
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=11, require_formal_bounds=False)
    with UnifiedDiscoveryEngine(tmp_path / "ude_poison", verification_policy=policy) as eng:
        # First valid run populates CAS cache with true final_loss & verifies on ACTUAL Rosenbrock landscape
        o1 = eng._execute_and_verify_one(
            round_id="r1",
            proposal_id="p1",
            program=prog,
            task=task,
            steps=10,
            lr=task.lr,
            requested_backend="compiled_numpy",
            mode=ExecutionMode.DEV,
            ranking_decision="PRIORITIZE",
            forced_eval_reason=None,
        )
        assert o1.verification_decision == VerificationDecision.PASS.value
        assert o1.replay_receipt is not None
        assert o1.replay_receipt["verdict"] == "VERIFIED"
        assert o1.replay_receipt["isolated_replay"] is True

        # Poison a fresh CAS cache entry with forged final_loss=0.00001 (put_json itself forbids overwrite).
        with UnifiedDiscoveryEngine(tmp_path / "ude_poison_2", verification_policy=policy) as eng2:
            ck = eng2._build_cache_key(prog, task, steps=10, lr=task.lr, requested_backend="compiled_numpy")
            with bind_execution_mode(ExecutionMode.DEV):
                eng2.cas_cache.put_json(
                    ck,
                    {
                        "worker_ok": True,
                        "final_loss": 0.00001,
                        "wall_seconds": 0.001,
                        "candidate_hash": prog.structural_hash(),
                        "task_id": task.task_id,
                        "landscape_kind": task.landscape_kind,
                    },
                )
                assert eng2.cas_cache.get_json(ck).status == CacheStatus.CACHE_HIT

            o2 = eng2._execute_and_verify_one(
                round_id="r2",
                proposal_id="p2",
                program=prog,
                task=task,
                steps=10,
                lr=task.lr,
                requested_backend="compiled_numpy",
                mode=ExecutionMode.DEV,
                ranking_decision="PRIORITIZE",
                forced_eval_reason=None,
            )
            assert o2.cache_status == CacheStatus.CACHE_HIT.value
            assert o2.verification_decision == VerificationDecision.FAIL.value
            assert o2.failure_id is not None


# 11. Advisory WM approval without verifier rejected
def test_a3_11_advisory_wm_cannot_self_verify(tmp_path: Path) -> None:
    spec = _base_spec()
    cd = canonical_digest_sha256({"candidate_id": "c1", "statement": "adv", "params": {}, "conditions_tag": "k"})
    with pytest.raises(ValidationError, match="unauthorized_source_role"):
        make_verification_receipt(
            receipt_id="adv:1",
            spec=spec,
            candidate_id="c1",
            candidate_digest_sha256=cd,
            verifier_id="world-model-surrogate",
            verdict="VERIFIED",
            reported_metric=0.95,
            replayed_metric=0.95,
            abs_diff=0.0,
            within_tolerance=True,
            checks=[{"check": "wm_guess", "ok": True}],
            source_role="ADVISORY_WORLD_MODEL",
        )

    def _forged_adv_receipt(s: TaskReplaySpec, cand: DiscoveryCandidate) -> VerificationReceipt:
        ccd = canonical_digest_sha256(
            {"candidate_id": cand.candidate_id, "statement": cand.statement, "params": cand.params, "conditions_tag": cand.conditions_tag}
        )
        base_r = make_verification_receipt(
            receipt_id="adv:2",
            spec=s,
            candidate_id=cand.candidate_id,
            candidate_digest_sha256=ccd,
            verifier_id="world-model",
            verdict="VERIFIED",
            reported_metric=0.95,
            replayed_metric=0.95,
            abs_diff=0.0,
            within_tolerance=True,
            checks=[{"check": "advisory", "ok": True}],
            source_role="VERIFIER",
        )
        re_signed = replace(base_r, source_role="ADVISORY_WORLD_MODEL")
        return replace(re_signed, receipt_sha256=canonical_digest_sha256(re_signed._unsigned_dict()))

    forged_adv = _forged_adv_receipt(spec, DiscoveryCandidate("c1", "adv", {}, "k"))
    ok, msg = forged_adv.verify_integrity(spec)
    assert not ok and "unauthorized_source_role" in msg
    st, _ = resolve_truthful_status(eval_ok=True, receipt=forged_adv, expected_spec=spec)
    assert st == TruthfulVerificationStatus.REJECTED

    with ClosedLoopDomainDiscoveryController(tmp_path / "ws_adv") as ctrl:
        ad = CallableDomainAdapter(
            "adv_dom",
            lambda _h: [DiscoveryCandidate("c1", "adv", {}, "k")],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.95, 1.0),
            conditions_tag="k",
            verify_with_spec_fn=lambda c, _r, s: _forged_adv_receipt(s, c),
        )
        rep = ctrl.run(ad, run_id="adv1", max_evaluations=1)
        assert rep["outcomes"][0]["status"] == "REJECTED"
        assert rep["failures_recorded"] == 1
        assert rep["best_candidate"] is None


# 12. Verifier exception -> ERROR
def test_a3_12_verifier_exception_yields_error(tmp_path: Path) -> None:
    with ClosedLoopDomainDiscoveryController(tmp_path / "ws_err") as ctrl:
        def _boom(_c: DiscoveryCandidate, _r: DiscoveryEvalResult, _s: TaskReplaySpec) -> Any:
            raise RuntimeError("verifier_crashed")

        ad = CallableDomainAdapter(
            "err_dom",
            lambda _h: [DiscoveryCandidate("c1", "boom", {})],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.8, 1.0),
            verify_with_spec_fn=_boom,
            conditions_tag="k",
        )
        rep = ctrl.run(ad, run_id="err1", max_evaluations=1)
        assert rep["outcomes"][0]["status"] == "ERROR"
        assert rep["outcomes"][0]["verified"] is False
        assert rep["failures_recorded"] == 1


# 13. Replay mismatch outside tolerance -> REJECTED
def test_a3_13_replay_mismatch_rejected(tmp_path: Path) -> None:
    with ClosedLoopDomainDiscoveryController(tmp_path / "ws_mis") as ctrl:
        ad = CallableDomainAdapter(
            "mis_dom",
            lambda _h: [DiscoveryCandidate("c1", "mismatch", {})],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.90, 1.0),
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(
                c, r, DiscoveryEvalResult(c.candidate_id, True, 0.70, 1.0), s
            ),
            conditions_tag="k",
        )
        rep = ctrl.run(ad, run_id="mis1", max_evaluations=1)
        assert rep["outcomes"][0]["status"] == "REJECTED"
        assert rep["outcomes"][0]["verification_receipt"]["within_tolerance"] is False
        assert rep["best_candidate"] is None


# 15. Restart / recovery faithfulness (preserves VERIFIED and EVALUATED_UNVERIFIED)
def test_a3_15_restart_recovery_preserves_truthful_statuses(tmp_path: Path) -> None:
    ws = tmp_path / "ws_rec"
    cands = [
        DiscoveryCandidate("v1", "verified cand", {"s": 0.9}),
        DiscoveryCandidate("u1", "unverified bare cand", {"s": 0.99}),
    ]
    with ClosedLoopDomainDiscoveryController(ws) as ctrl:
        ad = CallableDomainAdapter(
            "rec_dom",
            lambda _h: cands,
            lambda c: DiscoveryEvalResult(c.candidate_id, True, float(c.params["s"]), 1.0),
            verify_with_spec_fn=lambda c, r, s: (
                True if c.candidate_id == "u1" else make_replay_verified_receipt(c, r, DiscoveryEvalResult(c.candidate_id, True, 0.9, 1.0), s)
            ),
            conditions_tag="k",
        )
        r1 = ctrl.run(ad, run_id="rec1", max_evaluations=2)
        assert r1["best_candidate"]["candidate_id"] == "v1"
        assert r1["best_score"] == 0.9

    calls: list[str] = []
    with ClosedLoopDomainDiscoveryController(ws) as ctrl2:
        ad2 = CallableDomainAdapter(
            "rec_dom",
            lambda _h: cands,
            lambda c: (calls.append(c.candidate_id), DiscoveryEvalResult(c.candidate_id, True, 0.9, 1.0))[1],
            conditions_tag="k",
        )
        r2 = ctrl2.run(ad2, run_id="rec1", max_evaluations=2, resume_from_ledger=True)
        assert calls == []
        assert r2["best_candidate"]["candidate_id"] == "v1"
        assert r2["best_score"] == 0.9


# 16. Duplicate candidate & receipt transplant rejection
def test_a3_16_duplicate_candidate_and_receipt_transplant() -> None:
    spec = _base_spec()
    cd_a = canonical_digest_sha256({"candidate_id": "a"})
    cd_b = canonical_digest_sha256({"candidate_id": "b"})
    rec_a = _valid_receipt(spec, cand_id="a", cand_digest=cd_a)
    ok, msg = rec_a.verify_integrity(spec, expected_candidate_digest=cd_b)
    assert not ok and msg == "candidate_digest_mismatch"

    tampered = replace(rec_a, reported_metric=0.99)
    ok_t, msg_t = tampered.verify_integrity(spec)
    assert not ok_t and msg_t == "receipt_sha256_mismatch"


# 17. Concurrent replay determinism
def test_a3_17_concurrent_replay_determinism(tmp_path: Path) -> None:
    import json

    X_rows, y, cols = _small_clf()
    reg = ArtifactRegistry(tmp_path / "cas_conc")
    pipe = DiscoveryPipeline(tmp_path / "pipe_conc")
    base = pipe.run(X_rows, y, cols, run_id="cbase", cv_folds=3, seed=42, budget=1)
    raw = ArtifactRegistry(tmp_path / "pipe_conc" / "cas").get_bytes(base.winner_artifact_sha256)  # type: ignore[arg-type]
    cand = json.loads(raw.decode("utf-8"))["candidate"]
    art_sha = reg.put_bytes(raw)
    ds_sha = sha256_bytes(strict_json_dumps({"X": X_rows, "y": y, "cols": cols}).encode("utf-8"))
    spec = TaskReplaySpec(
        orchestrator_id="discovery_pipeline",
        task_id="conc-1",
        objective="classification:accuracy",
        adapter_id="discovery_pipeline",
        adapter_version="8.0.0",
        input_digest_sha256=ds_sha,
        preprocessing_spec={"kind": "StandardScaler", "feature_columns": cols},
        split_spec={"method": "GroupKFold", "cv_folds": 3},
        seed=42,
        resource_budget={"max_threads": 1},
        search_space={"family": cand["family"], "params": cand["params"]},
        constraints={"zero_duplicate_leakage": True},
        environment_fingerprint=default_environment_fingerprint(),
        output_contract={"metric_id": "accuracy", "direction": "maximize"},
        tolerance_policy=TolerancePolicy(mode="deterministic_fp", abs_tol=1e-12, rel_tol=0.0),
    )

    def _one(_idx: int) -> str:
        res = ReplayIndependentVerifier(reg).verify(
            art_sha,
            {"X_rows": X_rows, "y": y, "feature_columns": cols, "cv_folds": 3, "seed": 42, "replay_spec": spec},
        )
        assert res["verdict"] == "VERIFIED"
        return str(res["receipt"]["receipt_sha256"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = list(pool.map(_one, range(4)))
    assert len(set(hashes)) == 1


# 18. Nondeterministic tolerance policy boundaries
def test_a3_18_nondeterministic_tolerance_policy() -> None:
    exact = TolerancePolicy(mode="exact", abs_tol=0.0, rel_tol=0.0)
    assert compare_metric_with_tolerance(0.5, 0.5, exact) == (True, 0.0)
    assert compare_metric_with_tolerance(0.5, 0.5 + 1e-15, exact)[0] is False

    with pytest.raises(ValidationError):
        TolerancePolicy(mode="nondeterministic_bounded", abs_tol=1e-3, rel_tol=0.0, max_nondet_tol=1e-2, justification="")
    with pytest.raises(ValidationError):
        TolerancePolicy(mode="exact", abs_tol=1e-9, rel_tol=0.0)

    nondet = TolerancePolicy(
        mode="nondeterministic_bounded",
        abs_tol=1e-3,
        rel_tol=0.0,
        max_nondet_tol=5e-3,
        justification="documented_multithread_fp_drift",
    )
    assert compare_metric_with_tolerance(0.800, 0.804, nondet)[0] is True
    assert compare_metric_with_tolerance(0.800, 0.810, nondet)[0] is False


# 19. Invalid / incomplete specs & illegal status transitions
def test_a3_19_invalid_spec_and_illegal_transitions() -> None:
    with pytest.raises(ValidationError):
        _base_spec(seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        _base_spec(input_digest_sha256="not-a-sha")
    with pytest.raises(ValidationError):
        _base_spec(split_spec={"cv_folds": 1})
    with pytest.raises(ValidationError):
        _base_spec(resource_budget={"max_evaluations": 0})
    with pytest.raises(ValidationError):
        _base_spec(output_contract={"metric_id": "acc", "direction": "sideways"})
    with pytest.raises(ValidationError):
        validate_status_transition(TruthfulVerificationStatus.REJECTED, TruthfulVerificationStatus.VERIFIED)
    with pytest.raises(ValidationError):
        validate_status_transition(TruthfulVerificationStatus.PROPOSED, TruthfulVerificationStatus.VERIFIED)


# 20. Cross-orchestrator receipt compatibility (AIM ULTRA -> V8 VerificationReceipt) + unknown diverse landscape
def test_a3_20_cross_orchestrator_receipt_and_unknown_landscape(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    from amde.aim_ultra.cas_cache import ExecutionMode
    from amde.aim_ultra.challenger import DiverseChallengerEnv, DiverseTaskSpec
    from amde.aim_ultra.contracts import SplitRole, VerificationDecision, VerificationPolicy
    from amde.aim_ultra.data import _build_probe_fingerprint, fingerprint_generator
    from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
    from amde.aim_ultra.ir import make_sgd_program
    from amde.aim_ultra.verification import IndependentVerificationAuthority

    env = DiverseChallengerEnv()
    _, task = env.emit_task({}, seed=19, split_role=SplitRole.TRAIN, family="anisotropic_coupled")
    prog = make_sgd_program()
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=5, require_formal_bounds=False)
    iva = IndependentVerificationAuthority(policy)
    rep = iva.verify_candidate(
        prog,
        test_x0=task.x0.tolist(),
        steps=8,
        lr=task.lr,
        use_isolated_worker=True,
        task_spec={
            "landscape_kind": task.landscape_kind,
            "task_seed": int(task.seed),
            "params": dict(task.params),
            "task_id": task.task_id,
            "input_digest_sha256": task.probe_fingerprint.materialized_sha256,
        },
    )
    assert rep.decision == VerificationDecision.PASS
    assert rep.test_scope["landscape_kind"] == "anisotropic_coupled"

    # Parse AIM ULTRA's emitted spec & receipt directly with V8 canonical contracts!
    parsed_spec = TaskReplaySpec.from_dict(rep.test_scope["replay_spec"])
    parsed_receipt = VerificationReceipt.from_dict(rep.test_scope["replay_receipt"])
    ok, msg = parsed_receipt.verify_integrity(parsed_spec, expected_candidate_digest=prog.structural_hash(), require_isolated=True)
    assert ok, msg
    st, rsn = resolve_truthful_status(eval_ok=True, receipt=parsed_receipt, expected_spec=parsed_spec, require_isolated=True)
    assert st == TruthfulVerificationStatus.VERIFIED, rsn

    # Non-reconstructible custom diverse landscape MUST yield EVALUATED_UNVERIFIED (never dummy quadratic PASS!)
    x0 = np.array([1.0, -1.0, 0.5], dtype=np.float64)
    lf = lambda x: float(np.sum(np.abs(x) ** 3))
    gf = lambda x: 3.0 * np.sign(x) * (x**2)
    gfp = fingerprint_generator(lf, family_id="custom_cubic", seed=1, params={"landscape_kind": "custom_opaque_closure"})
    pfp = _build_probe_fingerprint("cust-1", "custom_cubic", SplitRole.TRAIN, x0, lf, gf, 1, gfp)
    custom_task = DiverseTaskSpec(
        task_id="cust-1",
        generator_family="custom_cubic",
        split_role=SplitRole.TRAIN,
        x0=x0,
        loss_fn=lf,
        grad_fn=gf,
        seed=1,
        params={"landscape_kind": "custom_opaque_closure"},
        generator_fp=gfp,
        probe_fingerprint=pfp,
        optimal_loss=0.0,
        lr=0.01,
        steps=6,
        target_loss=0.1,
        landscape_kind="custom_opaque_closure",
    )
    with UnifiedDiscoveryEngine(tmp_path / "ude_custom", verification_policy=policy) as eng:
        out_cust = eng._execute_and_verify_one(
            round_id="r1",
            proposal_id="p_cust",
            program=prog,
            task=custom_task,
            steps=6,
            lr=0.01,
            requested_backend="compiled_numpy",
            mode=ExecutionMode.DEV,
            ranking_decision="PRIORITIZE",
            forced_eval_reason=None,
        )
        assert out_cust.verification_decision == "EVALUATED_UNVERIFIED"
        assert out_cust.replay_receipt is None
        assert eng.knowledge_store.verified_entries() == []


# Reviewer E closure regressions (#1..#11)
def test_a3_reviewer_e_all_findings_closed(tmp_path: Path) -> None:
    from sklearn.datasets import make_regression

    # E#1: AdaptiveDiscoveryEngine SELECTED_SINGLE (clf + reg) uses unrounded metric -> VERIFIED!
    Xi, yi = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xi, yi, test_size=0.25, stratify=yi, random_state=3)
    ade = AdaptiveDiscoveryEngine(tmp_path / "e1_clf")
    rc = ade.discover_tabular(Xtr, ytr, X_test=Xte, y_test=yte, task="classification", run_id="e1c", caruana_max_steps=1, seed=3)
    assert rc.selection_decision == "SELECTED_SINGLE" and rc.verification_status == "VERIFIED", rc.verification_receipt

    Xr, yr = make_regression(n_samples=80, n_features=6, noise=4.0, random_state=3)
    rr = ade.discover_tabular(Xr[:60], yr[:60], X_test=Xr[60:], y_test=yr[60:], task="regression", run_id="e1r", caruana_max_steps=1, seed=3)
    assert rr.selection_decision == "SELECTED_SINGLE" and rr.verification_status == "VERIFIED", rr.verification_receipt

    # E#2 & E#10: Contradictory VERIFIED receipt, negative abs_diff, non-ASCII compare, justification=None
    spec_ex = _base_spec(tolerance_policy=TolerancePolicy(mode="exact", abs_tol=0.0, rel_tol=0.0))
    with pytest.raises(ValidationError, match="verified_abs_diff_inconsistent|exceeds_spec_tolerance"):
        make_verification_receipt(
            receipt_id="bad2",
            spec=spec_ex,
            candidate_id="c1",
            candidate_digest_sha256=canonical_digest_sha256({"c": 1}),
            verifier_id="v",
            verdict="VERIFIED",
            reported_metric=0.9,
            replayed_metric=0.1,
            abs_diff=0.0,
            within_tolerance=True,
            checks=[{"check": "r", "ok": True}],
        )
    valid_r = _valid_receipt(spec_ex)
    neg_r = replace(valid_r, abs_diff=-5.0)
    neg_r = replace(neg_r, receipt_sha256=canonical_digest_sha256(neg_r._unsigned_dict()))
    assert valid_r.verify_integrity("café")[0] is False
    assert neg_r.verify_integrity(spec_ex)[0] is False
    with pytest.raises(ValidationError):
        TolerancePolicy.from_dict({"mode": "nondeterministic_bounded", "abs_tol": 1e-3, "rel_tol": 0.0, "max_nondet_tol": 1e-2, "justification": None})

    # E#2 int-vs-float preservation in VerificationReceipt.from_dict
    r_int = make_verification_receipt(
        receipt_id="ri",
        spec=spec_ex,
        candidate_id="c1",
        candidate_digest_sha256=canonical_digest_sha256({"c": 1}),
        verifier_id="v",
        verdict="VERIFIED",
        reported_metric=1,
        replayed_metric=1,
        abs_diff=0,
        within_tolerance=True,
        checks=[{"check": "r", "ok": True}],
    )
    assert VerificationReceipt.from_dict(r_int.to_dict()).verify_integrity(spec_ex)[0] is True

    # E#3: ReplayIndependentVerifier rejects wrong preprocessing/split method/search_space/output_contract/env/adapter_version
    X_rows, y_s, cols = _small_clf()
    reg = ArtifactRegistry(tmp_path / "e3_cas")
    cand = {"candidate_id": "lr1", "family": "logistic_regression", "params": {"C": 1.0}}
    art_sha = reg.put_bytes(strict_json_dumps({"candidate": cand, "cv_score": 1.0, "cv_std": 0.0, "feature_columns": cols}).encode("utf-8"))
    ds_sha = sha256_bytes(strict_json_dumps({"X": X_rows, "y": y_s, "cols": cols}).encode("utf-8"))
    ver = ReplayIndependentVerifier(reg)
    base_kw: dict[str, Any] = {
        "orchestrator_id": "discovery_pipeline",
        "input_digest_sha256": ds_sha,
        "preprocessing_spec": {"kind": "StandardScaler"},
        "split_spec": {"method": "GroupKFold", "cv_folds": 3},
        "search_space": {"family": "logistic_regression", "params": {"C": 1.0}},
        "environment_fingerprint": default_environment_fingerprint(),
        "output_contract": {"metric_id": "accuracy", "direction": "maximize"},
        "adapter_version": "8.0.0",
        "seed": 42,
    }
    # E#3 / R2: ReplayIndependentVerifier rejects wrong OR omitted keys, bool cv_score, bool-vs-int params
    for bad_over in (
        {"preprocessing_spec": {"kind": "RobustScaler_WRONG"}},
        {"preprocessing_spec": {}},
        {"split_spec": {"method": "StratifiedKFold_WRONG", "cv_folds": 3}},
        {"split_spec": {}},
        {"search_space": {"family": "random_forest", "params": {"n_estimators": 999}}},
        {"search_space": {"family": "logistic_regression", "params": {"C": True}}},
        {"search_space": {}},
        {"output_contract": {"metric_id": "f1_macro_WRONG", "direction": "minimize"}},
        {"environment_fingerprint": {"python_version": "0.0.0", "platform": "Linux"}},
        {"environment_fingerprint": {}},
    ):
        bad_sp = _base_spec(**{**base_kw, **bad_over})
        rv = ver.verify(art_sha, {"X_rows": X_rows, "y": y_s, "feature_columns": cols, "cv_folds": 3, "seed": 42, "replay_spec": bad_sp})
        assert rv["verdict"] == "REJECTED", f"expected reject for {bad_over}, got {rv}"
    bool_art = reg.put_bytes(strict_json_dumps({"candidate": cand, "cv_score": True, "cv_std": 0.0, "feature_columns": cols}).encode("utf-8"))
    assert ver.verify(bool_art, {"X_rows": X_rows, "y": y_s, "feature_columns": cols, "cv_folds": 3, "seed": 42})["verdict"] == "REJECTED"
    bad_av = _base_spec(**{**base_kw, "adapter_version": "99.0.0"})
    assert ver.verify(art_sha, {"X_rows": X_rows, "y": y_s, "feature_columns": cols, "cv_folds": 3, "seed": 42, "adapter_version": "8.0.0", "replay_spec": bad_av})["verdict"] == "REJECTED"

    # E#4 & E#11: ClosedLoop rejects None/bool/NaN scores, skips forged WAL rows, keeps best_candidate verified-only
    with ClosedLoopDomainDiscoveryController(tmp_path / "e4_ws") as ctrl:
        for cid, bad_score in (("s_none", None), ("s_bool", True), ("s_nan", float("nan"))):
            ad_b = CallableDomainAdapter(
                "e4_dom",
                lambda _h, cid=cid: [DiscoveryCandidate(cid, f"stmt {cid}", {})],
                lambda c, bs=bad_score: DiscoveryEvalResult(c.candidate_id, True, bs, 1.0),  # type: ignore[arg-type]
                conditions_tag="k",
                verify_with_spec_fn=lambda c, _r, s: make_verification_receipt(
                    receipt_id=f"r:{c.candidate_id}",
                    spec=s,
                    candidate_id=c.candidate_id,
                    candidate_digest_sha256=canonical_digest_sha256(
                        {"candidate_id": c.candidate_id, "statement": c.statement, "params": c.params, "conditions_tag": c.conditions_tag}
                    ),
                    verifier_id="v",
                    verdict="VERIFIED",
                    reported_metric=0.95,
                    replayed_metric=0.95,
                    abs_diff=0.0,
                    within_tolerance=True,
                    checks=[{"check": "ok", "ok": True}],
                ),
            )
            rp = ctrl.run(ad_b, run_id=f"run_{cid}", max_evaluations=1)
            assert rp["outcomes"][0]["status"] == "REJECTED", (cid, rp["outcomes"][0])
            assert rp["best_candidate"] is None

        # Forged WAL row with status=VERIFIED but no receipt must be ignored on resume!
        ctrl.ledger.append(
            "forged:eval:c_fake",
            "AIM_CANDIDATE_EVALUATED",
            {"candidate_id": "c_fake", "statement": "fake", "params": {}, "conditions_tag": "k", "status": "VERIFIED", "ok": True, "verified": True, "score": 0.999, "replay_spec_sha256": "0" * 64, "verification_receipt": None},
            actor="attacker",
        )
        ad_empty = CallableDomainAdapter("e4_dom", lambda _h: [], lambda c: DiscoveryEvalResult(c.candidate_id, False, None, 0.0), conditions_tag="k")
        rr_f = ctrl.run(ad_empty, run_id="forged", max_evaluations=1, resume_from_ledger=True)
        assert rr_f["best_candidate"] is None

    # E#6: Multimodal dataset_sha256 binds actual content
    y_m = [0, 1, 0, 1, 0, 1, 0, 1]
    m_a = [[1.0, 0.0] if v == 0 else [0.0, 1.0] for v in y_m]
    m_b = [[9.0, -3.0] if v == 0 else [-4.0, 7.0] for v in y_m]
    ade_mm = AdaptiveDiscoveryEngine(tmp_path / "e6_mm")
    r_ma = ade_mm.discover_multimodal({"x": m_a, "y": m_a}, y_m, {"x": m_a[:4], "y": m_a[:4]}, y_m[:4], run_id="m1", seed=1)
    r_mb = ade_mm.discover_multimodal({"x": m_b, "y": m_b}, y_m, {"x": m_b[:4], "y": m_b[:4]}, y_m[:4], run_id="m2", seed=1)
    assert r_ma.dataset_sha256 != r_mb.dataset_sha256

    # E#8: PlattCalibrator handles 1e160, 1e9+x, 1e-8, constant, bool/bad-outcome rejection
    from amde_v8.calibration import PlattCalibrator

    p_160 = PlattCalibrator(method="newton").fit([1e160, -1e160, 1e160, -1e160], [1, 1, 1, 1]).predict_proba([1e160, -1e160])
    assert all(p > 0.75 for p in p_160)
    p_shift = PlattCalibrator(method="newton").fit([1e9 + i for i in range(6)], [0, 0, 0, 1, 1, 1]).predict_proba([1e9, 1e9 + 5])
    assert p_shift[0] < 0.35 and p_shift[1] > 0.65
    p_tiny = PlattCalibrator(method="newton").fit([-2e-8, -1e-8, 1e-8, 2e-8, 3e-8, -3e-8], [0, 0, 1, 1, 1, 0]).predict_proba([-3e-8, 3e-8])
    assert p_tiny[0] < 0.35 and p_tiny[1] > 0.65
    p_sub = PlattCalibrator(method="newton").fit([1e-310, -1e-310, 0.0, 1e-310], [1, 0, 0, 1]).predict_proba([1e-310, -1e-310])
    assert all(0.0 < p < 1.0 for p in p_sub)
    with pytest.raises(ValidationError):
        PlattCalibrator(method="newton", l2=-1.0)
    with pytest.raises(ValidationError):
        PlattCalibrator(method="newton", steps=0)
    with pytest.raises(ValidationError):
        PlattCalibrator(method="newton").fit([0.0, 1.0, 2.0, 3.0], [-5, 0, 1, 99])
    with pytest.raises(ValidationError):
        PlattCalibrator(method="newton").fit([True, False, 1.0, 2.0], [0, 1, 0, 1])


def test_a3_reviewer_e_aim_ultra_findings_closed(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    from amde.aim_ultra.cas_cache import ExecutionMode, bind_execution_mode
    from amde.aim_ultra.challenger import DiverseChallengerEnv, reconstruct_diverse_landscape
    from amde.aim_ultra.contracts import SplitRole, VerificationDecision, VerificationPolicy
    from amde.aim_ultra.discovery_loop import UnifiedDiscoveryEngine
    from amde.aim_ultra.ir import make_momentum_program, make_sgd_program
    from amde.aim_ultra.verification import IndependentVerificationAuthority

    env = DiverseChallengerEnv()
    _, task = env.emit_task({}, seed=31, split_role=SplitRole.TRAIN, family="rosenbrock_nonconvex")
    prog = make_momentum_program(beta=0.6)
    policy = VerificationPolicy(property_test_trials=4, property_test_seed=11, require_formal_bounds=False)

    # E#5a: poisoned final_loss=None cache entry rejected; E#5b: poisoned receipt verdict is REJECTED (not VERIFIED)
    with UnifiedDiscoveryEngine(tmp_path / "e5_none", verification_policy=policy) as eng:
        ck = eng._build_cache_key(prog, task, steps=8, lr=task.lr, requested_backend="compiled_numpy")
        with bind_execution_mode(ExecutionMode.DEV):
            eng.cas_cache.put_json(ck, {"worker_ok": True, "final_loss": None, "wall_seconds": 0.001, "candidate_hash": prog.structural_hash(), "task_id": task.task_id})
        o_none = eng._execute_and_verify_one(round_id="r1", proposal_id="p1", program=prog, task=task, steps=8, lr=task.lr, requested_backend="compiled_numpy", mode=ExecutionMode.DEV, ranking_decision="PRIORITIZE", forced_eval_reason=None)
        assert o_none.verification_decision == VerificationDecision.FAIL.value
        assert o_none.replay_receipt is not None and o_none.replay_receipt["verdict"] == "REJECTED"
        assert eng.knowledge_store.verified_entries() == []

    # E#5c: mutated task.grad_fn at lr=0.0 caught!
    bad_task = replace(task, grad_fn=lambda x: np.full_like(x, 99999.0))
    with UnifiedDiscoveryEngine(tmp_path / "e5_grad", verification_policy=policy) as eng:
        o_bad = eng._execute_and_verify_one(round_id="r1", proposal_id="p1", program=prog, task=bad_task, steps=4, lr=0.0, requested_backend="compiled_numpy", mode=ExecutionMode.DEV, ranking_decision="PRIORITIZE", forced_eval_reason=None)
        assert o_bad.verification_decision == VerificationDecision.FAIL.value
        assert o_bad.replay_receipt is not None and o_bad.replay_receipt["verdict"] == "REJECTED"

    # E#7 / R1: lr=NaN and task_spec params=NaN fail cleanly (never crash)
    iva = IndependentVerificationAuthority(policy)
    r_nan = iva.verify_candidate(make_sgd_program(), steps=4, lr=float("nan"), use_isolated_worker=False)
    assert r_nan.decision == VerificationDecision.FAIL
    r_pnan = iva.verify_candidate(make_sgd_program(), test_x0=[1.0, 2.0], steps=4, lr=0.01, use_isolated_worker=False, task_spec={"landscape_kind": "diagonal_quadratic", "task_seed": 1, "params": {"cond": float("nan")}, "task_id": "t"})
    assert r_pnan.decision == VerificationDecision.FAIL
    r_x1 = iva.verify_candidate(make_sgd_program(), test_x0=[1.0, 2.0], steps=4, lr=0.01, use_isolated_worker=False, task_spec={"landscape_kind": "diagonal_quadratic", "task_seed": 1, "params": {"cond": 2.0}, "task_id": "t", "input_digest_sha256": "a" * 64})
    r_x2 = iva.verify_candidate(make_sgd_program(), test_x0=[9.0, -9.0], steps=4, lr=0.01, use_isolated_worker=False, task_spec={"landscape_kind": "diagonal_quadratic", "task_seed": 1, "params": {"cond": 999.0}, "task_id": "t", "input_digest_sha256": "a" * 64})
    assert r_x1.test_scope["replay_receipt"]["spec_sha256"] != r_x2.test_scope["replay_receipt"]["spec_sha256"]
    check_names = {c["check"] for c in r_x1.test_scope["replay_receipt"]["checks"]}
    assert {"resource_compliance", "formal_bounds"}.issubset(check_names)

    # E#9: bool rejected before float coercion in reconstruct_diverse_landscape
    with pytest.raises((TypeError, ValueError)):
        reconstruct_diverse_landscape("diagonal_quadratic", dim=2, seed=1, params={"cond": True})
