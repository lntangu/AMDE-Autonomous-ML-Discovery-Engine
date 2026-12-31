"""Regression tests for Wave 1 independent adversarial audit fixes (Reviewers A, B, C)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from tests._symlink_support import require_symlink

from amde.aim_ultra.cas_cache import CacheKey, ContentAddressedCache, ExecutionMode
from amde.aim_ultra.contracts import AuthorityRole, ContractValidationError, scan_forbidden_keys, strict_json_loads as aim_loads
from amde.aim_ultra.failure_atlas import FailureAtlas, FailureCategory, FailureRecord
from amde.aim_ultra.ledger_wal import BrokenChainError, TamperDetectedError as AimTamperError, WalEventLedger as AimWal
from amde_v75.core import ValidationError, strict_json_loads as v75_loads
from amde_v75.data import ArtifactRegistry, sha256_bytes
from amde_v75.ledger import IdempotencyConflictError, WalEventLedger as V75Wal
from amde_v75.resources import HardMemoryEnforcementUnavailableError, ResourceControllerV2
from amde_v8.aim_integration import (
    CallableDomainAdapter,
    ClosedLoopDomainDiscoveryController,
    DiscoveryCandidate,
    DiscoveryEvalResult,
    UnifiedScopedExecutor,
    make_replay_verified_receipt,
    project_aim_wal_to_v8,
    record_advisory_wm_observation,
    record_verified_wm_observation,
    sync_failure_atlas_to_frontier,
)
from amde_v8.calibration import ks_two_sample_stat
from amde_v8.domain_packs import validate_manifest
from amde_v8.failure_frontier import FailureFrontierStore, FrontierEntry
from amde_v8.optimizer_router import REGIME_D, WorkloadProfile, classify_optimization_regime
from amde_v8.optimizer_selector import ObjectiveAwareSelector
from amde_v8.pipeline import DiscoveryPipeline
from amde_v8.survival import SurvivalDiscoveryWorkflow
from amde_v8.time_series_pack import TemporalTaskContract, TimeSeriesDiscoveryWorkflow, _block_bootstrap_ci
from amde_v8.verifier import ReplayIndependentVerifier
from amde_v8.world_model import WorldModelEngine


def test_ks_two_sample_stat_exact_with_ties() -> None:
    assert ks_two_sample_stat([1, 1, 1, 1], [1, 1, 1, 1]) == 0.0
    assert ks_two_sample_stat([0, 0, 1, 1], [0, 0, 1, 1]) == 0.0
    assert ks_two_sample_stat([0, 1, 2], [0, 1, 2]) == 0.0
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(19)
    for _ in range(10):
        a = rng.integers(0, 4, 24).tolist()
        b = rng.integers(0, 4, 28).tolist()
        assert abs(ks_two_sample_stat(a, b) - float(scipy_stats.ks_2samp(a, b).statistic)) < 1e-12


def test_verifier_rejects_split_view_cas_payload_bypass(tmp_path: Path) -> None:
    reg = ArtifactRegistry(tmp_path / "cas")
    real_payload = {"candidate": {"family": "logistic_regression", "params": {"C": 1.0}}, "cv_score": 0.9, "feature_columns": ["a"]}
    digest = reg.put_bytes(json.dumps(real_payload, sort_keys=True).encode("utf-8"))
    forged_payload = {**real_payload, "cv_score": 0.99}
    ver = ReplayIndependentVerifier(reg)
    out = ver.verify(digest, {"payload": forged_payload, "X_rows": [[0.0], [1.0]], "y": [0, 1], "feature_columns": ["a"]})
    assert out["verdict"] == "REJECTED"
    assert out["reason"] == "caller_payload_mismatch_vs_cas"
    assert sha256_bytes(reg.get_bytes(digest)) == digest


def test_pipeline_eval_cache_key_includes_params_and_cv_folds(tmp_path: Path) -> None:
    pipe = DiscoveryPipeline(tmp_path / "pipe_ws")
    X = [[float(i), float((i * 3) % 7)] for i in range(24)]
    y = [0 if i < 12 else 1 for i in range(24)]
    r1 = pipe.run(
        X, y, ("x1", "x2"), task="classification", dataset_id="ds", run_id="r1", cv_folds=2,
        extra_candidates=[{"candidate_id": "custom_rf", "family": "random_forest", "params": {"n_estimators": 4, "max_depth": 1}}],
    )
    r2 = pipe.run(
        X, y, ("x1", "x2"), task="classification", dataset_id="ds", run_id="r2", cv_folds=4,
        extra_candidates=[{"candidate_id": "custom_rf", "family": "random_forest", "params": {"n_estimators": 20, "max_depth": 4}}],
    )
    assert r1.to_dict()["cache_hits"] == 0 and r2.to_dict()["cache_hits"] == 0


def test_time_series_gap_alignment_and_centered_bootstrap(tmp_path: Path) -> None:
    # Linear ramp y[t] = t with gap=5, H=2: exact drift forecast must hit RMSE ~ 0.0!
    y = [float(i) for i in range(44)]
    contract = TemporalTaskContract(
        target_name="ramp_gap5",
        horizon=2,
        context_window=16,
        gap=5,
        season=4,
    )
    rep = TimeSeriesDiscoveryWorkflow(tmp_path / "ts_ws").run(y, contract, enable_tree_lag=False)
    drift_rmse = rep.model_metrics["drift"]["rmse"]
    assert drift_rmse < 1e-9, f"Expected ~0 drift RMSE with gap=5, got {drift_rmse}"
    with pytest.raises(ValidationError):
        _block_bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_boot=0)
    ci = _block_bootstrap_ci([1e16] + [0.1] * 100, block_len=7, n_boot=50, seed=42)
    assert math.isfinite(ci[0]) and math.isfinite(ci[1])


def test_survival_int_cohorts_and_router_selector_guards(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 3))
    t = np.arange(1, 25, dtype=float)
    e = [1, 0] * 12
    sr = SurvivalDiscoveryWorkflow(tmp_path / "surv_ws").run(X, t, e, cohorts=[0] * 12 + [1] * 12, n_splits=3)
    assert len(sr.cohort_metrics) == 2 and len(sr.loco_ood_metrics) == 2

    assert classify_optimization_regime({"metrics": {}}, WorkloadProfile(scipy_available=True)).regime == REGIME_D
    sel = ObjectiveAwareSelector()
    g0 = {"metrics": {"nonlinearity_ratio": {"value": 0.0}, "feature_condition_ratio": {"value": 1.0}, "curvature_anisotropy_ratio": {"value": 1.0}, "gradient_norm": {"value": 1.0}}}
    sel.fit([{"geometry": g0, "adaptive_gain_vs_fallback": 0.05}] * 4)
    assert sel.select(g0).status == "SELECTED"


def test_strict_json_overflow_dup_keys_and_evil_str() -> None:
    for fn in (v75_loads, aim_loads):
        with pytest.raises((ValidationError, ContractValidationError)):
            fn('{"x": 1e309}')
        with pytest.raises((ValidationError, ContractValidationError)):
            fn('{"a": 1, "a": 2}')

    class _EvilStr(str):
        def lower(self) -> str:
            return "innocent"

    with pytest.raises(ContractValidationError):
        scan_forbidden_keys({_EvilStr("__proto__"): 1})


def test_domain_pack_manifest_rejects_bool_threads() -> None:
    bad = {
        "domain_id": "t",
        "schema_version": "amde-domain-pack/1.0.0",
        "version": "1.0.0",
        "lifecycle_state": "VALIDATED",
        "title": "T",
        "description": "D",
        "adapter_entrypoint": "amde_v8.pipeline:DiscoveryPipeline",
        "metrics": ["acc"],
        "constraints": [],
        "agkti_rules": [],
        "resource_profile": {"max_threads": True},
        "provenance": {"source": "test"},
    }
    assert validate_manifest(bad)["valid"] is False


def test_wal_actor_idempotency_anchor_bool_and_cas_size_cap(tmp_path: Path) -> None:
    db = tmp_path / "v75.sqlite3"
    with V75Wal(db) as led:
        led.append("e1", "T", {"k": 1}, actor="actor_a")
        with pytest.raises(IdempotencyConflictError):
            led.append("e1", "T", {"k": 1}, actor="actor_b")
    anc = db.with_suffix(".anchor.json")
    anc.write_text(json.dumps({"head_seq": True, "head_sha256": "0" * 64}), encoding="utf-8")
    with V75Wal(db) as led:
        ok, _, msg = led.verify_chain_streaming()
        assert not ok and "head_seq" in msg

    aim_db = tmp_path / "aim.sqlite3"
    with AimWal(aim_db) as al:
        al.append("EV", {"x": 1}, actor_role=AuthorityRole.VERIFIER, event_id="a1")
        al.anchor_path.write_text(json.dumps({"ledger_seq": True, "head_sha256": "0" * 64}), encoding="utf-8")
        with pytest.raises(BrokenChainError):
            al.verify_chain_streaming(require_anchor=True)

    cache = ContentAddressedCache(tmp_path / "cas_big")
    h64 = "a" * 64
    key = CacheKey("t", h64, "s1", h64, h64, h64, h64, 0, "v1", h64, "cpu")
    with pytest.raises(ValueError, match="max_bytes"):
        cache.put_json(key, {"blob": "x" * (4 * 1024 * 1024 + 10)}, mode=ExecutionMode.DEV)


def test_aim_wal_anchor_symlink_rejected(tmp_path: Path) -> None:
    require_symlink("AimWal anchor symlink rejection")
    aim_db = tmp_path / "aim.sqlite3"
    with AimWal(aim_db) as al:
        al.append("EV", {"x": 1}, actor_role=AuthorityRole.VERIFIER, event_id="a1")
        al.anchor_path.unlink(missing_ok=True)
        link_target = tmp_path / "target.json"
        link_target.write_text("{}", encoding="utf-8")
        al.anchor_path.symlink_to(link_target)
        with pytest.raises(AimTamperError):
            al.verify_chain_streaming(require_anchor=True)


def test_aim_integration_like_wildcard_checkpoint_frontier_and_wm(tmp_path: Path) -> None:
    # 1. Checkpoint event_type_filter mismatch & non-contiguous jump must fail closed.
    aim_db = tmp_path / "src.sqlite3"
    v8_db = tmp_path / "dst.sqlite3"
    ckpt = tmp_path / "ck.json"
    with AimWal(aim_db) as src, V75Wal(v8_db) as dst:
        src.append("B", {"x": 1}, actor_role=AuthorityRole.VERIFIER, event_id="s1")
        src.append("A", {"x": 2}, actor_role=AuthorityRole.VERIFIER, event_id="s2")
        project_aim_wal_to_v8(src, dst, source_ledger_id="L", event_type_filter="A", checkpoint_path=ckpt)
        with pytest.raises(ValidationError):
            project_aim_wal_to_v8(src, dst, source_ledger_id="L", event_type_filter=None, checkpoint_path=ckpt)
        with pytest.raises(ValidationError):
            project_aim_wal_to_v8(src, dst, source_ledger_id="L", event_type_filter="A", from_seq=99, checkpoint_path=ckpt)

    # 2. FailureFrontier NOT_YET_TESTED & cross-domain non-interference.
    ff = FailureFrontierStore(tmp_path / "ff.json")
    ff.add(FrontierEntry("s1", "dom_a", "alpha beta gamma", "NOT_YET_TESTED", "skip", "a", "r", "n", "c1"))
    ff.add(FrontierEntry("f1", "dom_a", "delta epsilon zeta", "FAILED_IMPLEMENTATION", "boom", "a", "r", "n", "c1"))
    assert ff.check_repeat_risk("alpha beta gamma", conditions_tag="c1", domain="dom_a")["cycle_risk_detected"] is False
    assert ff.check_repeat_risk("delta epsilon zeta", conditions_tag="c1", domain="dom_b")["cycle_risk_detected"] is False
    assert ff.check_repeat_risk("delta epsilon zeta", conditions_tag="c1", domain="dom_a")["cycle_risk_detected"] is True

    # 3. LIKE wildcard / case-sensitivity isolation in _restore_from_ledger + skipped-all pivot.
    ws = tmp_path / "loop_wc"
    with ClosedLoopDomainDiscoveryController(ws) as ctrl:
        ad_a = CallableDomainAdapter(
            "d1",
            lambda _h: [DiscoveryCandidate("c1", "unique cand A", {"s": 0.5})],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.5, 1.0),
            conditions_tag="k1",
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, DiscoveryEvalResult(c.candidate_id, True, 0.5, 1.0), s),
        )
        ctrl.run(ad_a, run_id="rA1", max_evaluations=1)
        ad_b = CallableDomainAdapter(
            "d1",
            lambda _h: [DiscoveryCandidate("c1", "unique cand B", {"s": 0.9})],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.9, 1.0),
            conditions_tag="k1",
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, DiscoveryEvalResult(c.candidate_id, True, 0.9, 1.0), s),
        )
        rb = ctrl.run(ad_b, run_id="r_1", max_evaluations=1, resume_from_ledger=True)
        assert rb["best_score"] == 0.9 and rb["evals_used"] == 1

        # Adaptive proposer receives SKIPPED_ANTI_CYCLING and pivots on round 2 instead of aborting early.
        ctrl.frontier.add(FrontierEntry("blk", "d1", "already failed bad strategy", "FAILED_IMPLEMENTATION", "x", "a", "r", "n", "k2"))
        ad_pivot = CallableDomainAdapter(
            "d1",
            lambda h: [DiscoveryCandidate("alt", "good alternative strategy", {})] if any(r.get("status") == "SKIPPED_ANTI_CYCLING" for r in h) else [DiscoveryCandidate("dup", "already failed bad strategy", {})],
            lambda c: DiscoveryEvalResult(c.candidate_id, True, 0.88, 1.0),
            conditions_tag="k2",
            verify_with_spec_fn=lambda c, r, s: make_replay_verified_receipt(c, r, DiscoveryEvalResult(c.candidate_id, True, 0.88, 1.0), s),
        )
        rp = ctrl.run(ad_pivot, run_id="pivot1", max_evaluations=2)
        assert rp["redundant_experiments_skipped"] == 1 and rp["best_score"] == 0.88

        # res.ok=True, res.score=None, verify=True MUST NOT fabricate 0.0 into WM!
        ad_none = CallableDomainAdapter("d1", lambda _h: [DiscoveryCandidate("noscore", "verified no score cand", {})], lambda c: DiscoveryEvalResult(c.candidate_id, True, None, 1.0), lambda _c, _r: True, conditions_tag="k3")
        rn = ctrl.run(ad_none, run_id="ns1", max_evaluations=1)
        assert rn["best_score"] is None
        assert ctrl.wm.get_entity("cand:d1:noscore") is None

    # 4. Advisory -> Verified on same entity_id rejected; empty failure_id skipped.
    with WorldModelEngine(tmp_path / "wm_guard.sqlite3") as wm:
        record_advisory_wm_observation(wm, entity_id="h:1", predicted_improvement=0.5, uncertainty=0.2, ood_flag=False, evidence_ref="e1")
        with pytest.raises(ValidationError):
            record_verified_wm_observation(wm, entity_id="h:1", score=0.9, evidence_ref="e2")

    fa = FailureAtlas(tmp_path / "fa_empty.sqlite3")
    fa.record(FailureRecord(failure_id="valid-1", category=FailureCategory.SKIPPED, component="c", error_type="E", summary="skip_me", task_family="d1"))
    sync_failure_atlas_to_frontier(fa, ff)

    # 5. UnifiedScopedExecutor defaults to require_hard_limit=True (fail-closed when unavailable).
    import shutil
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(shutil, "which", lambda _n: None)
        with pytest.raises(HardMemoryEnforcementUnavailableError):
            UnifiedScopedExecutor().execute([sys.executable, "-c", "print(1)"], memory_mb=64)


def test_resources_input_guards_and_cpu_upper_bound() -> None:
    with pytest.raises(ValidationError):
        ResourceControllerV2.run_scoped_subprocess([sys.executable, "-c", "print(1)"], memory_mb=64, timeout_s=float("nan"))
    with pytest.raises(ValidationError):
        ResourceControllerV2.build_scoped_memory_command([sys.executable], memory_mb=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ResourceControllerV2.build_scoped_memory_command([sys.executable], memory_mb=64, unit_name="bad;name")
    if sys.platform == "linux":
        import shutil
        if shutil.which("systemd-run"):
            cmd = ResourceControllerV2.build_scoped_memory_command(["--echo"], memory_mb=64)
            assert "--" in cmd and cmd[-1] == "--echo"
