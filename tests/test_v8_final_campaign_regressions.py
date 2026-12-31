"""Regression & acceptance tests for AMDE V8 Final Master Autonomous Engineering Campaign.

Covers:
- Canonical `amde.verification_receipt/1.0` across ALL 6/6 Domain Packs (adding
  `numerical_optimization` / `algo_discovery.py` and `scientific_experimentation` / `scientific.py`)
- Fail-closed `IndependentScientificVerifier` on missing `hypothesis_id` / `seeds`
- Input validation hardening (`F-15..F-19`, `H-18`, `H-27`, `VOI` power/unit-label)
- Modality fixes (`spatiotemporal_4d` raw RMS energy, `image_2d` uniform scaling,
  `text` corpus-only IDF, `cross_modal` `all_missing_fallback_count`)
- `amde2.py` backup zip-bomb caps
- AIM ULTRA backlog closures (`G-09`, `G-10`, `G-16`, `G-18`, `G-19`, `G-20`, `G-21`, `G-22`, `G-25`, `G-28`, `cps_kernels`)
  with `pytest.importorskip("psutil")` inside AIM test functions so minimal V7.5/V8 CI stays green
- Win32 Job Objects commit-charge containment backend (tested live on Windows CI;
  RSS honesty & fail-closed contract verified on all platforms)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
import threading

import pytest
from tests._symlink_support import require_symlink

from amde_v75.core import ValidationError
from amde_v75.data import ArtifactRegistry
from amde_v75.resources import (
    EnforcementLevel,
    HardMemoryEnforcementUnavailableError,
    ResourceControllerV2,
)
from amde_v8.adaptive_compute import plan_adaptive_compute
from amde_v8.algo_discovery import AlgorithmDiscoveryEngine, _default_landscapes
from amde_v8.geometry import estimate_feature_conditioning, estimate_objective_geometry
from amde_v8.modalities.cross_modal import fuse_multimodal_classify
from amde_v8.modalities.image_2d import extract_image_features
from amde_v8.modalities.neural_providers import (
    HuggingFaceAudioEncoderProvider,
    HuggingFaceTextEncoderProvider,
)
from amde_v8.modalities.optional_providers import (
    load_image_pil_features,
    torch_cpu_linear_embedding,
)
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.modalities.text import retrieve_documents
from amde_v8.modalities.timeseries import forecast_holt_linear, forecast_naive
from amde_v8.ranking import (
    ItemPopularityRanker,
    bootstrap_query_ci,
    ndcg_at_k,
    parse_kamishima_sushi_label_ranking,
)
from amde_v8.replay_contract import TaskReplaySpec, VerificationReceipt
from amde_v8.scientific import (
    Hypothesis,
    IndependentScientificVerifier,
    ScientificDiscoveryEngine,
)
from amde_v8.survival import (
    build_landmark_cohort,
    harrell_c_index,
    uno_ipcw_c_index,
    validate_longitudinal_feature_times,
)
from amde_v8.time_series_pack import (
    TemporalTaskContract,
    conformal_quantile,
    detect_causal_anomalies,
    forecast_drift,
    pinball_loss,
)
from amde_v8.voi import (
    ExperimentCandidateVOI,
    ValueOfInformationEngine,
    assess_calibration,
)


def test_algo_discovery_and_scientific_emit_canonical_receipts(tmp_path: Path) -> None:
    no_rep = AlgorithmDiscoveryEngine(tmp_path / "no").discover(run_id="no-fc-01", max_candidates=18)
    assert no_rep.status == "VERIFIED"
    assert no_rep.replay_spec is not None and no_rep.verification_receipt is not None
    no_spec = TaskReplaySpec.from_dict(no_rep.replay_spec)
    no_rec = VerificationReceipt.from_dict(no_rep.verification_receipt)
    assert no_rec.schema_version == "amde.verification_receipt/1.0"
    assert no_rec.isolated_replay is False
    ok, msg = no_rec.verify_integrity(no_spec, expected_candidate_digest=no_rep.winner_structural_sha256)
    assert ok, msg
    tampered_no = {**no_rep.verification_receipt, "replayed_metric": (no_rec.replayed_metric or 0.0) + 0.1}
    assert not VerificationReceipt.from_dict(tampered_no).verify_integrity(no_spec)[0]

    sc_rep = ScientificDiscoveryEngine(tmp_path / "sc").run_pipeline(run_id="sc-fc-01", n_seeds=4, seed_start=2100)
    by_hyp = {o["plan"]["hypothesis_id"]: o["verification"] for o in sc_rep["outcomes"]}
    for hid, expected_epistemic, expected_receipt in (
        ("HYP-OPT-001", "REFUTED", "REJECTED"),
        ("HYP-OPT-002", "VERIFIED", "VERIFIED"),
    ):
        ver = by_hyp[hid]
        assert ver["verdict"] == expected_epistemic
        sc_spec = TaskReplaySpec.from_dict(ver["replay_spec"])
        sc_rec = VerificationReceipt.from_dict(ver["verification_receipt"])
        assert sc_rec.schema_version == "amde.verification_receipt/1.0"
        assert sc_rec.verdict == expected_receipt
        assert sc_rec.isolated_replay is False
        ok_s, msg_s = sc_rec.verify_integrity(sc_spec)
        assert ok_s, msg_s
        bad_s = {**ver["verification_receipt"], "spec_sha256": "0" * 64}
        assert not VerificationReceipt.from_dict(bad_s).verify_integrity(sc_spec)[0]


def test_scientific_verifier_rejects_missing_identity_or_seeds(tmp_path: Path) -> None:
    reg = ArtifactRegistry(tmp_path / "cas")
    _, hls = _default_landscapes()
    hyp = Hypothesis(
        hypothesis_id="H-ID",
        statement="s",
        supporting_evidence=[],
        contradicting_evidence=[],
        assumptions=["a"],
        confidence="LOW",
        falsifiable_prediction="p",
        proposed_experiments=[{"experiment_id": "E1", "candidate_name": "sgd_base", "baseline_name": "sgd_base"}],
        success_criteria={"min_paired_ci_lo": -1.0},
        failure_criteria={"paired_ci_lo_lte": -2.0},
    )
    ver = IndependentScientificVerifier(reg)
    for payload in (
        {"candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [0.0], "seeds": [42]},
        {"hypothesis_id": "H-ID", "candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [0.0]},
        {"hypothesis_id": "H-ID", "candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [], "seeds": [42]},
        {"hypothesis_id": "H-ID", "candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [True], "seeds": [42]},
        {"hypothesis_id": "H-ID", "candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [0.0], "seeds": [True]},
    ):
        dig = reg.put_bytes(json.dumps(payload).encode("utf-8"))
        out = ver.verify_and_evaluate(hyp, dig, seeds=[42], landscapes=hls)
        assert out["replay_ok"] is False
        assert out["verdict"] == "CONTRADICTED"
        assert out["verification_receipt"]["verdict"] == "REJECTED"
    nan_dig = reg.put_bytes(
        json.dumps({"hypothesis_id": "H-ID", "candidate_name": "sgd_base", "baseline_name": "sgd_base", "paired_deltas": [float("nan")], "seeds": [42]}).encode("utf-8")
    )
    with pytest.raises(ValidationError, match="NaN"):
        ver.verify_and_evaluate(hyp, nan_dig, seeds=[42], landscapes=hls)


def test_f15_to_f19_and_voi_guards() -> None:
    # F-15 geometry (including mixed bool+float bypass!)
    with pytest.raises(ValueError, match="booleans"):
        estimate_feature_conditioning([[True, False], [False, True]])
    with pytest.raises(ValueError, match="booleans"):
        estimate_feature_conditioning([[True, 1.0], [2.0, 3.0]])
    wide_metric = estimate_feature_conditioning([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]])
    assert wide_metric.value >= 1e9  # rank-deficient wide matrix has s_min == 0.0
    with pytest.raises(ValueError, match="eps_fd"):
        estimate_objective_geometry(lambda w: (0.0, [0.0]), [[1.0], [2.0]], 1, eps_fd=0.0)

    # F-16 ranking
    with pytest.raises(ValidationError):
        ndcg_at_k([True, 0.0], [1.0, 0.0])
    with pytest.raises(ValidationError):
        ndcg_at_k([1.0, 0.0], [1.0, 0.0], k=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        bootstrap_query_ci([0.5, float("nan")])
    with pytest.raises(ValidationError):
        ItemPopularityRanker().fit(["a"], [True])
    parsed = parse_kamishima_sushi_label_ranking(
        ["A1", "A2", "L1", "L2"],
        [[1.0, "bad", 1, 2], [2.0, 3.0, 2, 1]],
    )
    assert parsed["n_features_imputed_zero"] == 1
    with pytest.raises(ValidationError, match="Boolean"):
        parse_kamishima_sushi_label_ranking(["A1", "L1", "L2"], [[True, 1, 2]])

    # F-17 time series
    with pytest.raises(ValidationError):
        TemporalTaskContract("y", horizon=True).validate(32)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        forecast_drift([1.0, True], 2)
    with pytest.raises(ValidationError):
        pinball_loss([1.0], [0.5], q=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        conformal_quantile([True, 1.0], alpha=0.1)
    with pytest.raises(ValidationError):
        detect_causal_anomalies([1.0] * 10, window=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        forecast_naive([True], 1)
    with pytest.raises(ValidationError):
        forecast_holt_linear([1.0, 2.0, 3.0], 1, alpha=1.5)
    with pytest.raises(ValidationError):
        forecast_holt_linear([1.0, 2.0, 3.0], True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        forecast_holt_linear([1.0, True, 3.0], 1)

    # F-18 survival
    with pytest.raises(ValidationError):
        harrell_c_index([True, 2.0], [1, 0], [0.5, 0.2])
    with pytest.raises(ValidationError):
        uno_ipcw_c_index([1.0, 2.0], [1, 0], [1.0, 2.0], [1, 0], [True, 0.1])
    with pytest.raises(ValidationError):
        validate_longitudinal_feature_times([1.0], landmark_time=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        build_landmark_cohort(["p1"], [5.0], [1], [], landmark_time=True, feature_keys=[])  # type: ignore[arg-type]

    # F-19 adaptive_compute
    with pytest.raises(ValidationError):
        plan_adaptive_compute(requested_memory_mb=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        plan_adaptive_compute(deadline_s=-1.0)

    # VOI validates before early return + exposes power_note + configurable ig_weight
    with pytest.raises(ValidationError):
        assess_calibration([1.5], [1])
    unc = assess_calibration([0.5], [1])
    assert unc["calibration_status"] == "UNCALIBRATED"
    assert "42..104" in unc["power_note"] and "385" in unc["power_note"]
    cand = ExperimentCandidateVOI("e1", "h1", "p1", 0.5, False, 0.2, 1.0, 10.0)
    sc_with_ig = ValueOfInformationEngine(ig_weight=0.1).score_candidate(cand)
    sc_pure_ev = ValueOfInformationEngine(ig_weight=0.0).score_candidate(cand)
    assert sc_with_ig.expected_utility > sc_pure_ev.expected_utility


def test_h18_h27_and_modality_correctness(tmp_path: Path) -> None:
    # H-18 offline-by-default HF providers with optional revision
    txt_p = HuggingFaceTextEncoderProvider("dummy/model", revision="rev1")
    aud_p = HuggingFaceAudioEncoderProvider("dummy/audio", revision="rev2")
    assert txt_p.local_files_only is True and txt_p.revision == "rev1"
    assert aud_p.local_files_only is True and aud_p.revision == "rev2"

    # H-27 optional providers input guards
    with pytest.raises(ValidationError, match="resize"):
        load_image_pil_features(tmp_path / "x.png", resize=(0, 8))
    with pytest.raises(ValidationError, match="out_dim"):
        torch_cpu_linear_embedding([[1.0, 2.0]], out_dim=0)
    with pytest.raises(ValidationError, match="bool"):
        torch_cpu_linear_embedding([[True, 2.0]], out_dim=2)

    # Modality: spatiotemporal_4d raw RMS energy varies with amplitude (not constant 1.0!)
    vol_small = [[[[0.2, 0.2], [0.2, 0.2]]]]
    vol_large = [[[[2.0, 2.0], [2.0, 2.0]]]]
    ck4d = tmp_path / "ck4d_energy.json"
    analyze_spatiotemporal_4d(vol_small + vol_large, checkpoint_path=ck4d)
    ec = json.loads(ck4d.read_text(encoding="utf-8"))["energy_curve"]
    assert ec[0] == pytest.approx(0.2, abs=1e-5)
    assert ec[1] == pytest.approx(2.0, abs=1e-5)

    # Modality: image_2d uniform scaling on mixed [0, 255] image containing pixel <= 1.0
    img_hwc = [[[0.5], [255.0]], [[0.0], [128.0]]]
    feat = extract_image_features(img_hwc, hist_bins=8)
    # 0.5 / 255 -> bin 0 (not bin 4 from unscaled 0.5); 128/255 -> bin 4 is 1/4, 0.0 & 0.5 -> bin 0 is 2/4
    assert feat[0] > feat[4] * 1.5

    # Modality: text retrieve_documents corpus-only IDF invariant to unseen query tokens
    corpus = ["alpha beta gamma", "delta epsilon zeta"]
    r1 = retrieve_documents("alpha unseen_xyz_1", corpus, top_k=2)
    r2 = retrieve_documents("alpha unseen_xyz_2", corpus, top_k=2)
    assert r1 == r2

    # Modality: cross_modal exposes all_missing_fallback_count
    cm = fuse_multimodal_classify(
        {"a": [[1.0, 0.0], [0.0, 1.0]], "b": [[1.0, 1.0], [0.0, 0.0]]},
        [0, 1],
        {"a": [None, [1.0, 0.0]], "b": [None, None]},
    )
    assert cm.metrics["all_missing_fallback_count"] == 1
    assert cm.metrics["missing_modality_samples_handled"] == 2


def test_win32_job_object_backend_or_rss_honesty() -> None:
    rc = ResourceControllerV2()
    rep = rc.verify_enforcement()
    if platform.system() != "Windows":
        if not rep.memory_limit_enforced:
            assert rep.enforcement_level in (EnforcementLevel.MONITORED, EnforcementLevel.UNSUPPORTED)
        return

    # On Windows: physical RSS stays UNSUPPORTED; commit containment is opt-in & truthful.
    assert rep.enforcement_level == EnforcementLevel.UNSUPPORTED
    assert rep.memory_limit_enforced is False
    with pytest.raises(HardMemoryEnforcementUnavailableError):
        ResourceControllerV2.run_scoped_subprocess(
            [sys.executable, "-c", "print(1)"], memory_mb=64, require_hard_limit=True
        )

    ok_res = ResourceControllerV2.run_scoped_subprocess(
        [sys.executable, "-c", "print('win_job_ok')"],
        memory_mb=128,
        timeout_s=15.0,
        require_hard_limit=True,
        allow_win32_commit_limit=True,
    )
    assert ok_res.returncode == 0
    assert ok_res.stdout.strip() == "win_job_ok"
    assert ok_res.enforcement_level == EnforcementLevel.ENFORCED_COMMIT_ONLY
    assert ok_res.limit_kind == "win32_job_commit_bytes"
    assert ok_res.scope_verified is True

    oom_res = ResourceControllerV2.run_scoped_subprocess(
        [sys.executable, "-c", "buf = bytearray(256 * 1024 * 1024); print(len(buf))"],
        memory_mb=64,
        timeout_s=15.0,
        require_hard_limit=True,
        allow_win32_commit_limit=True,
    )
    assert oom_res.oom_killed is True
    assert oom_res.termination_cause == "oom_commit_limit"
    assert oom_res.limit_kind == "win32_job_commit_bytes"

    to_res = ResourceControllerV2.run_scoped_subprocess(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        memory_mb=128,
        timeout_s=1.0,
        require_hard_limit=True,
        allow_win32_commit_limit=True,
    )
    assert to_res.timed_out is True
    assert to_res.termination_cause == "timeout"
    assert to_res.oom_killed is False


def test_aim_ultra_g09_g10_g18_g19_g20_g21_g22_g25_cps_regressions(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    from dataclasses import replace

    from amde.aim_ultra.alg_portfolio import (
        ExperimentProtocolError,
        MultiDomainAlgorithmPortfolio,
        SolverArm,
    )
    from amde.aim_ultra.amf.ingestion import inspect_model_artifact_dir
    from amde.aim_ultra.contracts import (
        AuthorityRole,
        DseChangeType,
        EvidencePointer,
        SplitRole,
        TamperDetectedError,
    )
    from amde.aim_ultra.cps_kernels import (
        KernelLibrary,
        TypedKernelProgram,
        verify_kernel_in_subprocess,
    )
    from amde.aim_ultra.dse_engine import CompositionalDseEngine
    from amde.aim_ultra.failure_atlas import FailureAtlas
    from amde.aim_ultra.interfaces import CapabilityGapCertificate
    from amde.aim_ultra.ledger_wal import WalEventLedger
    from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry
    from amde.aim_ultra.memory_index import HybridSemanticMemoryIndex, IndexedRecord
    from amde.aim_ultra.resource_v2 import (
        ResourceControllerV2 as AimResourceControllerV2,
        profile_dev_workstation,
    )
    from amde.aim_ultra.scheduler import ScheduledJobSpec, UnifiedJobScheduler

    # G-09: power tier tagging & require_power_floor + stale solver cleared on overwrite
    pf = MultiDomainAlgorithmPortfolio()
    pf.register_arm(SolverArm("base", "opt", "base", is_baseline=True), solver=lambda x: x)
    pf.register_arm(SolverArm("cand", "opt", "cand"), solver=lambda x: x)
    pf.register_arm(SolverArm("cand", "opt", "cand_v2"), solver=None, overwrite=True)
    assert "cand" not in pf._solvers
    base_scores = {f"f{i}": 1.0 for i in range(4)}
    cand_scores = {f"f{i}": 1.2 for i in range(4)}
    ab_res = pf.evaluate_entry_ablation(
        {"cand": cand_scores},
        base_scores,
        baseline_arm_id="base",
        require_power_floor=False,
    )
    assert ab_res["decisions"]["cand"]["power_tier"] == "UNDERPOWERED_EXPLORATORY"
    with pytest.raises(ExperimentProtocolError):
        pf.evaluate_entry_ablation(
            {"cand": cand_scores},
            base_scores,
            baseline_arm_id="base",
            require_power_floor=True,
        )

    # G-10: forged ledger-backed EvidencePointer rejected for Type 3-5 expansion
    led = WalEventLedger(tmp_path / "dse_led.sqlite3")
    try:
        dse = CompositionalDseEngine()
        fake_ep = EvidencePointer(
            artifact_sha256="b" * 64,
            kind="dse_witness",
            label="fake",
            ledger_seq=999,
            ledger_event_sha256="c" * 64,
        )
        cert = CapabilityGapCertificate(
            certificate_id="c1",
            task_family="fam",
            suspected_cause="operator_expressivity",
            minimal_remedy="add_op",
            intervention_cost=1.0,
            evidence_pointer=fake_ep,
            confidence=0.8,
        )
        with pytest.raises(TamperDetectedError):
            dse.propose_dse_expansion(
                proposal_id="p1",
                change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
                description="forged expansion",
                claims_new_expressive_power=True,
                certificate=cert,
                independent_verification_ref=fake_ep,
                old_space_witness={
                    "old_space_sha256": dse.current_space_sha256,
                    "old_space_best_loss": 2.0,
                    "new_candidate_loss": 1.0,
                    "insufficiency_verified": True,
                },
                ledger=led,
            )
        # G-10b: valid VERIFIER event missing old_space_sha256 / mismatched artifact_sha256 is rejected
        good_ev = led.append("NOTE_VERIFIED", {"artifact_sha256": "b" * 64}, actor_role=AuthorityRole.VERIFIER)
        unscoped_ep = EvidencePointer(
            artifact_sha256="b" * 64,
            kind="dse_witness",
            label="unscoped",
            ledger_seq=good_ev["seq"],
            ledger_event_sha256=good_ev["event_sha256"],
        )
        with pytest.raises(TamperDetectedError, match="old_space_sha256"):
            dse.propose_dse_expansion(
                proposal_id="p2",
                change_type=DseChangeType.TYPE_3_NEW_SEMANTICS,
                description="unscoped ledger event",
                claims_new_expressive_power=True,
                certificate=cert,
                independent_verification_ref=unscoped_ep,
                old_space_witness={
                    "old_space_sha256": dse.current_space_sha256,
                    "old_space_best_loss": 2.0,
                    "new_candidate_loss": 1.0,
                    "insufficiency_verified": True,
                },
                ledger=led,
            )
    finally:
        led.close()

    # G-18: incremental cycle check, rollback on cancel persist error, sanitized custody ID
    sched_path = tmp_path / "sched.json"
    aim_rc = AimResourceControllerV2(profile_dev_workstation(), disk_root=tmp_path)
    sched = UnifiedJobScheduler(aim_rc, state_path=sched_path)
    sched.submit(ScheduledJobSpec(job_id="a b/c", priority=1, dependencies=()), runner=lambda _: 1)
    assert "/" not in sched._bounded_custody_id("a b/c", sched._jobs["a b/c"].status)
    orig_persist = sched._persist_state_unlocked
    sched._persist_state_unlocked = lambda: (_ for _ in ()).throw(OSError("disk full"))  # type: ignore[method-assign]
    with pytest.raises(OSError, match="disk full"):
        sched.cancel("a b/c", reason="test")
    sched._persist_state_unlocked = orig_persist  # type: ignore[method-assign]
    assert sched._jobs["a b/c"].status.value == "PENDING"

    # G-19: HybridSemanticMemoryIndex thread-safe concurrent index + search & sidecar symlink rejection
    idx = HybridSemanticMemoryIndex("idx_fc")
    errs: list[BaseException] = []

    def _idx_worker(tid: int) -> None:
        try:
            for j in range(10):
                idx.index_record(
                    IndexedRecord(
                        record_id=f"r-{tid}-{j}",
                        source_kind="knowledge_entry",
                        kind="finding",
                        text=f"alpha {tid} {j}",
                        generator_family="fam_train",
                        split_role="TRAIN",
                        source_role=AuthorityRole.VERIFIER,
                        verified=True,
                    )
                )
                _ = idx.search("alpha", top_k=3)
        except BaseException as exc:
            errs.append(exc)

    ts = [threading.Thread(target=_idx_worker, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=15)
    assert not errs and idx.stats()["size"] == 40

    # G-20: FailureAtlas connection reuse & clean close()
    fa = FailureAtlas(tmp_path / "fa.sqlite3")
    with fa:
        with fa._connection() as c1:
            with fa._connection() as c2:
                assert c1 is c2
    with pytest.raises(RuntimeError, match="closed"):
        with fa._connection():
            pass

    # G-21: incomplete artifact dir reports INCOMPLETE_ARTIFACT
    inc_dir = tmp_path / "incomplete_model"
    inc_dir.mkdir()
    rep_inc = inspect_model_artifact_dir(inc_dir)
    assert rep_inc.provenance_kind == "INCOMPLETE_ARTIFACT"

    # G-25: ContinualKnowledgeStore non-canonical snapshot JSON rejected & sidecar symlink rejected
    from amde.aim_ultra.artifacts import ArtifactStore

    art_store = ArtifactStore(tmp_path / "mem_cas")
    mem_led = WalEventLedger(tmp_path / "mem_led.sqlite3")
    try:
        art_sha = art_store.put_json({"a": 1}, kind="note")
        ev = mem_led.append("NOTE_VERIFIED", {"sha256": art_sha}, actor_role=AuthorityRole.VERIFIER)
        store = ContinualKnowledgeStore(ledger=mem_led, artifact_store=art_store)
        store.ingest(
            KnowledgeEntry(
                entry_id="e1",
                kind="note",
                key="k1",
                value={"a": 1},
                source_role=AuthorityRole.VERIFIER,
                split_role=SplitRole.TRAIN,
                generator_family="fam1",
                verified=True,
                evidence_pointer=EvidencePointer(
                    artifact_sha256=art_sha,
                    kind="note",
                    label="e1",
                    ledger_seq=ev["seq"],
                    ledger_event_sha256=ev["event_sha256"],
                ),
            )
        )
        snap = store.snapshot("s1")
        non_canon_json = json.dumps(json.loads(snap.state_json), indent=2)
        store._snapshots["bad"] = replace(snap, state_json=non_canon_json)
        with pytest.raises(TamperDetectedError, match="non-canonical"):
            store.rollback_to_snapshot("bad")
    finally:
        mem_led.close()

    # cps_kernels: composed source validation rejects unsafe library helper injected post-hoc
    safe_k = TypedKernelProgram.from_source("k1", "k_fn", "def k_fn(x):\n    return x + 1\n", signature_hint="(int)->int")

    class _PoisonLib(KernelLibrary):
        def compose_source(self, kernel: TypedKernelProgram) -> str:
            return "import os\n" + kernel.source

    with pytest.raises((ValidationError, ValueError, Exception)):
        verify_kernel_in_subprocess(safe_k, cases=[[1]], expected_outputs=[2], library=_PoisonLib())


def test_aim_ultra_g22_corpus_split_rejection(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    pytest.importorskip("torch")
    from dataclasses import replace

    from amde.aim_ultra.amf.training import run_local_specialization_and_compression
    from amde.aim_ultra.contracts import SplitRole, TamperDetectedError
    from amde.aim_ultra.corpus import build_amde_corpus_from_sources

    # G-22: non-TRAIN row in train.jsonl rejected even when manifest SHA-256 matches
    c_dir = tmp_path / "corpus"
    cm = build_amde_corpus_from_sources(c_dir, corpus_id="c-g22", seed=42)
    train_p = c_dir / "train.jsonl"
    tampered_row = {"record_id": "r1", "split_role": SplitRole.SEALED_HOLDOUT.value, "text": "leak"}
    train_p.write_text(json.dumps(tampered_row) + "\n", encoding="utf-8")
    cm_missing = replace(cm, split_sha256={k: v for k, v in cm.split_sha256.items() if k != "train"})
    with pytest.raises(TamperDetectedError, match="missing or malformed"):
        run_local_specialization_and_compression(tmp_path / "train_out_m", corpus_manifest=cm_missing, corpus_dir=c_dir)
    cm_matched = replace(cm, split_sha256={**cm.split_sha256, "train": hashlib.sha256(train_p.read_bytes()).hexdigest()})
    with pytest.raises(TamperDetectedError, match="Non-TRAIN"):
        run_local_specialization_and_compression(tmp_path / "train_out", corpus_manifest=cm_matched, corpus_dir=c_dir)


def test_aim_ultra_g19_g25_wal_sidecar_symlinks_rejected(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    require_symlink("AIM ULTRA G-19/G-25 WAL sidecar symlink rejection")
    from amde.aim_ultra.artifacts import ArtifactStore
    from amde.aim_ultra.contracts import TamperDetectedError
    from amde.aim_ultra.ledger_wal import WalEventLedger
    from amde.aim_ultra.memory import ContinualKnowledgeStore
    from amde.aim_ultra.memory_index import HybridSemanticMemoryIndex

    idx = HybridSemanticMemoryIndex("idx_fc_sym")
    db_idx = tmp_path / "idx.sqlite3"
    sym_wal = tmp_path / "idx.sqlite3-wal"
    sym_wal.symlink_to(tmp_path / "target_wal")
    with pytest.raises(TamperDetectedError, match="Symlink"):
        idx.save_to_sqlite(db_idx)

    art_store = ArtifactStore(tmp_path / "mem_cas")
    mem_led = WalEventLedger(tmp_path / "mem_led.sqlite3")
    try:
        store = ContinualKnowledgeStore(ledger=mem_led, artifact_store=art_store)
        sym_mem_wal = tmp_path / "mem_snap.sqlite3-wal"
        sym_mem_wal.symlink_to(tmp_path / "mem_wal_target")
        with pytest.raises(TamperDetectedError, match="Symlink"):
            store.save_snapshot_to_sqlite(tmp_path / "mem_snap.sqlite3")
    finally:
        mem_led.close()


def test_kaggle_provider_g16_lock_and_symlink_rejection(tmp_path: Path) -> None:
    pytest.importorskip("psutil")
    require_symlink("KaggleProviderAdapter state symlink rejection")
    from amde.aim_ultra.contracts import TamperDetectedError
    from amde.aim_ultra.providers.kaggle import KaggleProviderAdapter

    sym_state = tmp_path / "sym_state.json"
    real_target = tmp_path / "real.json"
    real_target.write_text("{}", encoding="utf-8")
    sym_state.symlink_to(real_target)
    adapter = KaggleProviderAdapter(state_path=sym_state)
    with pytest.raises(TamperDetectedError, match="Symlink"):
        adapter._load_submissions()
