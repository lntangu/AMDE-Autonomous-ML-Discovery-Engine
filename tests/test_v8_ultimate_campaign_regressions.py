"""Round 2/3 regression tests for AMDE V8 Ultimate Total Engineering Campaign.

Covers newly discovered CRITICAL/HIGH defects from Reviewers F, G, H plus
canonical `amde.verification_receipt/1.0` CLI bundle replay for ranking, survival,
and time-series Domain Packs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

import numpy as np
import pytest
from tests._symlink_support import require_symlink

from amde_v75.classic import ClassicAutoMLPipeline, assert_zero_duplicate_leakage
from amde_v75.core import SecurityBoundaryError, ValidationError, redact_env
from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore
from amde_v75.ir import IRNode, IRProgram, canonicalize_program_ref, step_program_ref
from amde_v75.knowledge import AgktiKnowledgeClient
from amde_v75.sandbox import BoundedSubprocessRunner, safe_https_fetch
from amde_v8.cli import main as cli_main
from amde_v8.compat import build_logistic_regression
from amde_v8.evolution import ControlledSelfEvolution, EvolutionProposal, is_protected_path
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.modalities.text import TfidfVectorizerLite, retrieve_documents
from amde_v8.ranking import HybridRecommender, RankingDiscoveryWorkflow, evaluate_query_groups
from amde_v8.survival import SurvivalDiscoveryWorkflow
from amde_v8.task_contract import BudgetSpec, ConstraintSpec, ObjectiveSpec, TaskFamily, UniversalTaskSpec
from amde_v8.time_series_pack import TemporalTaskContract, TimeSeriesDiscoveryWorkflow, online_conformal_calibrate
from amde_v8.voi import ExperimentCandidateVOI, ValueOfInformationEngine, assess_calibration, evaluate_voi_policies


def _make_agkti_bundle(root: Path, files: dict[str, bytes]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict[str, object]] = {}
    for name, data in files.items():
        if not name.startswith("/") and ".." not in name:
            fp = root / name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(data)
        meta[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    pkg_sha = hashlib.sha256("\n".join(f"{k}:{meta[k]['sha256']}" for k in sorted(meta)).encode("utf-8")).hexdigest()
    (root / "manifest.json").write_text(json.dumps({"package_sha256": pkg_sha, "files": meta}), encoding="utf-8")
    return root


def test_h01_h02_agkti_traversal_and_post_verify_toctou(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    evil = _make_agkti_bundle(tmp_path / "evil", {"../secret.txt": b"top-secret"})
    with pytest.raises(SecurityBoundaryError):
        AgktiKnowledgeClient(evil)

    good = _make_agkti_bundle(
        tmp_path / "good",
        {
            "prevention_rules.json": json.dumps({"rules": [{"id": "PR-1"}]}).encode("utf-8"),
            "findings.jsonl": b"",
            "known_failure_modes.json": json.dumps({"failure_modes": []}).encode("utf-8"),
        },
    )
    cli = AgktiKnowledgeClient(good)
    # Tamper disk file after verify(): client must still serve cached verified bytes (no TOCTOU).
    (good / "prevention_rules.json").write_text('{"rules":[{"id":"EVIL"}]}', encoding="utf-8")
    assert cli.list_rules() == [{"id": "PR-1"}]


def test_h03_h04_h05_h06_h09_h10_h11_h12_v75_fixes(tmp_path: Path) -> None:
    # H-03: CAS shard symlink rejected before resolve()
    reg = ArtifactRegistry(tmp_path / "cas")
    dig = reg.put_bytes(b"hello")
    if os.name == "posix":
        reg2 = ArtifactRegistry(tmp_path / "cas2")
        target = tmp_path / "cas2" / "other"
        target.mkdir()
        (tmp_path / "cas2" / dig[:2]).symlink_to(target)
        with pytest.raises(SecurityBoundaryError):
            reg2.get_bytes(dig)

    # H-04: -0.0 bitwise sign parity
    p = IRProgram(
        "nz",
        IRNode("add", "scalar", (IRNode("const", "scalar", value=-0.0), IRNode("const", "scalar", value=-0.0))),
        IRNode("const", "scalar", value=-0.0),
        IRNode("var", "vec", name="g"),
    )
    c, _ = canonicalize_program_ref(p)
    assert math.copysign(1.0, c.m_expr.value) == -1.0
    _, nm, nv, _ = step_program_ref(p, [1.0], [0.0], [0.0], [0.0], [0.0], [0.0], 1.0, 0.1)
    assert math.copysign(1.0, nm[0]) == -1.0 and math.copysign(1.0, nv[0]) == -1.0

    # H-05 / H-06 / H-09: sandbox bounds, header override, env redaction
    with pytest.raises(ValidationError):
        BoundedSubprocessRunner().run(["echo", "x"], timeout_s=float("nan"))
    with pytest.raises(SecurityBoundaryError):
        safe_https_fetch("https://example.com", headers={"Host": "evil.example"})
    red = redact_env({"SAFE_VAR": "1", "DB_PASS": "x", "SESSION_COOKIE": "y", "LD_PRELOAD": "/tmp/x.so", "GITHUB_PAT": "z"})
    assert red == {"SAFE_VAR": "1"}

    # H-10: [1, 2] vs [1.0, 2.0] vs [-0.0, 2.0] duplicate leakage caught
    with pytest.raises(ValidationError, match="leakage"):
        assert_zero_duplicate_leakage([[1, 2]], [[1.0, 2.0]])
    with pytest.raises(ValidationError, match="leakage"):
        assert_zero_duplicate_leakage([[0, 2]], [[-0.0, 2.0]])

    # H-11 / H-12: bogus metric rejected & cv_folds cache isolation
    with pytest.raises(ValidationError, match="metric_id"):
        ClassicAutoMLPipeline(task="classification", metric_id="bogus_roc_auc")
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 3)).tolist()
    y = [0 if r[0] < 0 else 1 for r in X]
    pipe = ClassicAutoMLPipeline(task="classification", cv_folds=3, seed=7)
    r3 = pipe.fit_and_select(X, y, ["a", "b", "c"])
    pipe.cv_folds = 5
    r5 = pipe.fit_and_select(X, y, ["a", "b", "c"])
    assert r3.cache_hits == 0 and r5.cache_hits == 0

    # H-25: ExperimentStore.register_dataset updates parent_dataset_id on conflict
    with ExperimentStore(tmp_path / "exp.sqlite3") as es:
        dsha = "a" * 64
        es.register_dataset(DatasetSpec("d1", "v1", (10, 2), "float64", ("a", "b"), dsha, parent_dataset_id=None))
        es.register_dataset(DatasetSpec("d1", "v2", (10, 2), "float64", ("a", "b"), dsha, parent_dataset_id="parent0"))
        row = es._conn.execute("SELECT parent_dataset_id FROM datasets WHERE dataset_id='d1'").fetchone()
        assert row["parent_dataset_id"] == "parent0"


def test_g01_g02_aim_wal_anchor_tamper_and_truncation(tmp_path: Path) -> None:
    from amde.aim_ultra.contracts import AuthorityRole, TamperDetectedError
    from amde.aim_ultra.ledger_wal import WalEventLedger as AimWalEventLedger

    db = tmp_path / "aim.sqlite"
    with AimWalEventLedger(db) as led:
        led.append("E1", {"v": 1}, actor_role=AuthorityRole.VERIFIER, event_id="e1")
        led.export_anchor()
        # Normal append following export_anchor keeps anchor in sync.
        led.append("E2", {"v": 2}, actor_role=AuthorityRole.VERIFIER, event_id="e2")
        assert led.verify_chain_streaming(require_anchor=True)["count"] == 2
        # Tamper anchor -> append MUST fail closed without overwriting tamper evidence.
        led.anchor_path.write_text(json.dumps({"ledger_seq": 99, "head_sha256": "0" * 64}), encoding="utf-8")
        with pytest.raises(TamperDetectedError):
            led.append("E3", {"v": 3}, actor_role=AuthorityRole.VERIFIER, event_id="e3")

    # G-02: Deleting ledger_meta + tail-truncating events MUST fail closed against anchor.
    db2 = tmp_path / "aim2.sqlite"
    with AimWalEventLedger(db2) as led2:
        led2.append("E1", {"v": 1}, actor_role=AuthorityRole.VERIFIER, event_id="a1")
        led2.append("E2", {"v": 2}, actor_role=AuthorityRole.VERIFIER, event_id="a2")
        led2.export_anchor()
    conn = sqlite3.connect(str(db2))
    conn.execute("DELETE FROM ledger_meta;")
    conn.execute("DELETE FROM events WHERE seq = 2;")
    conn.commit()
    conn.close()
    with pytest.raises(TamperDetectedError):
        AimWalEventLedger(db2)


def test_g03_g04_g05_g06_aim_authority_and_nan_gates(tmp_path: Path) -> None:
    from amde.aim_ultra.agent_exec import ResearchProposal, SingleWriterExecutionGate, VerifierAttestation
    from amde.aim_ultra.artifacts import ArtifactStore
    from amde.aim_ultra.contracts import (
        AuthorityRole,
        ContractValidationError,
        EvidencePointer,
        QuarantineBlockedError,
        SplitRole,
        TamperDetectedError,
    )
    from amde.aim_ultra.ledger_wal import WalEventLedger as AimWalEventLedger
    from amde.aim_ultra.memory import ContinualKnowledgeStore, KnowledgeEntry

    # G-04: VERIFIER event with verdict="FAIL" rejected, and committed proposal cannot replay twice.
    with AimWalEventLedger(tmp_path / "ae.sqlite") as led:
        store = ArtifactStore(tmp_path / "blobs")
        gate = SingleWriterExecutionGate(ledger=led, artifact_store=store)
        prop = ResearchProposal(
            proposal_id="p1",
            author_role=AuthorityRole.PROPOSER,
            title="T",
            owned_paths=("src/a.py",),
            summary="test summary",
            base_commit_sha="c" * 40,
            patch_payload={"x": 1},
        )
        blob = store.put_json({"ok": False})
        ev_fail = led.append(
            "VERIFY", {"proposal_id": "p1", "proposal_sha256": prop.proposal_sha256(), "artifact_sha256": blob, "verdict": "FAIL"},
            actor_role=AuthorityRole.VERIFIER, event_id="vf1",
        )
        att_fail = VerifierAttestation(proposal_id="p1", proposal_sha256=prop.proposal_sha256(), verifier_role=AuthorityRole.VERIFIER, verdict="PASS", evidence_pointer=EvidencePointer(artifact_sha256=blob, kind="json", label="ver_fail", ledger_seq=ev_fail["seq"], ledger_event_sha256=ev_fail["event_sha256"]))
        with pytest.raises(QuarantineBlockedError):
            gate.execute_verified_proposal(prop, att_fail, lambda _: "bad")

        ev_ok = led.append(
            "VERIFY", {"proposal_id": "p1", "proposal_sha256": prop.proposal_sha256(), "artifact_sha256": blob, "verdict": "PASS"},
            actor_role=AuthorityRole.VERIFIER, event_id="vp1",
        )
        att_ok = VerifierAttestation(proposal_id="p1", proposal_sha256=prop.proposal_sha256(), verifier_role=AuthorityRole.VERIFIER, verdict="PASS", evidence_pointer=EvidencePointer(artifact_sha256=blob, kind="json", label="ver_ok", ledger_seq=ev_ok["seq"], ledger_event_sha256=ev_ok["event_sha256"]))
        assert gate.execute_verified_proposal(prop, att_ok, lambda _: "ok")["status"] == "COMMITTED"
        with pytest.raises(TamperDetectedError, match="already committed"):
            gate.execute_verified_proposal(prop, att_ok, lambda _: "replay")

    # G-05: split_role relabeling blocked in ContinualKnowledgeStore.
    with AimWalEventLedger(tmp_path / "mem.sqlite") as led:
        store = ArtifactStore(tmp_path / "mblobs")
        ks = ContinualKnowledgeStore(ledger=led, artifact_store=store)
        blob = store.put_json({"k": 1})
        ev = led.append(
            "VER", {"artifact_sha256": blob, "split_role": "HOLDOUT"}, actor_role=AuthorityRole.VERIFIER, event_id="m1"
        )
        bad_entry = KnowledgeEntry(
            entry_id="ke1", kind="fact", key="k", value={"v": 1}, source_role=AuthorityRole.VERIFIER,
            verified=True, generator_family="fam1", split_role=SplitRole.TRAIN,
            evidence_pointer=EvidencePointer(artifact_sha256=blob, kind="json", label="mem_ver", ledger_seq=ev["seq"], ledger_event_sha256=ev["event_sha256"]),
        )
        with pytest.raises(TamperDetectedError, match="split_role"):
            ks.ingest(bad_entry)

    # G-03 / G-06 require optional psutil (imported transitively by amf.benchmark -> resource_v2).
    pytest.importorskip("psutil")
    from amde.aim_ultra.amf.benchmark import ModelBenchmarkReport
    from amde.aim_ultra.amf.lifecycle import ModelLifecycleController
    from amde.aim_ultra.amf.registry import LicensePolicy, ModelCard, ModelProvenanceKind, ModelRegistry

    # G-06: NaN ModelBenchmarkReport rejected at construction.
    with pytest.raises((ContractValidationError, ValueError)):
        ModelBenchmarkReport(
            model_id="m1", suite_sha256="a" * 64, provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
            is_fixture_simulated=True, task_count=1, overall_accuracy=float("nan"), heldout_accuracy=0.5,
            invalid_output_rate=0.0, brier_score=None, ece_calibration=None, mean_latency_ms=1.0,
            throughput_tasks_per_s=1.0, peak_rss_mib=None, peak_vram_mib=None, total_tokens=1,
            total_cost_usd=0.0, context_efficiency=None, subjective_mean_separate=None, per_category={}, results=(),
        )

    # G-03: Forged LLM_PROPOSER AMF_LIFECYCLE_TRANSITION rejected during reload_from_ledger.
    with AimWalEventLedger(tmp_path / "lc.sqlite") as led:
        led.append(
            "AMF_LIFECYCLE_TRANSITION",
            {"controller_id": "default", "model_id": "m1", "from_state": None, "to_state": "ACTIVE", "actor_role": "PROMOTION_GATE", "reason": "forged"},
            actor_role=AuthorityRole.PROPOSER,
            event_id="forge1",
        )
        mreg = ModelRegistry(license_policy=LicensePolicy())
        mreg.discover(
            ModelCard(
                model_id="m1", family="test", architecture="test", version="1.0",
                source_provider="local", artifact_ref="fixture://m1", license_id="mit",
                permitted_usage=("research",), provenance_kind=ModelProvenanceKind.FIXTURE_SIMULATED,
                weight_sha256="b" * 64,
            )
        )
        with pytest.raises(TamperDetectedError):
            ModelLifecycleController(mreg, ledger=led)


def test_g07_g08_g15_f01_f02_f06_f10_f14_h16_h21_h22_h28(tmp_path: Path) -> None:
    from amde.aim_ultra.contracts import ContractValidationError, TamperDetectedError
    from amde.aim_ultra.providers.base import ProviderApprovalRequiredError
    from amde.aim_ultra.providers.connectors import (
        HuggingFaceHubAdapter,
        McpProviderAdapter,
        McpServerSpec,
        _materialize_verified_files,
    )
    from amde.aim_ultra.world_model import CalibratedDiscoveryWorldModel, DiscoveryPolicyValueModel

    # G-07: write-before-verify prevented
    dest = tmp_path / "dl"
    with pytest.raises(TamperDetectedError):
        _materialize_verified_files(
            provider="hf", target_ref="org/ds", dest_dir=dest,
            files_payload={"a.bin": b"tampered"}, expected_sha256_map={"a.bin": "0" * 64},
        )
    assert not (dest / "a.bin").exists()

    # G-08: MCP read-only blocks fs:write, git-push, fileWrite
    mcp = McpProviderAdapter(
        servers=[McpServerSpec("s", ("fs:write", "git-push", "fileWrite", "list_files"), read_only=True)],
        transport=lambda *a: {"ok": True},
    )
    for bad_tool in ("fs:write", "git-push", "fileWrite"):
        with pytest.raises(ProviderApprovalRequiredError):
            mcp.call_tool("s", bad_tool)
    with pytest.raises(ContractValidationError):
        HuggingFaceHubAdapter(transport=lambda *a: (200, b"", {})).download_job_outputs(
            "org/ds", tmp_path / "hf", filenames=["a.txt"], revision="main%2f..%2fbad"
        )

    # G-15: NaN rejected in DiscoveryPolicyValueModel
    wm = CalibratedDiscoveryWorldModel()
    pv = DiscoveryPolicyValueModel(wm)
    with pytest.raises(ContractValidationError):
        pv.evaluate({"best_score": float("nan")}, ["a", "b"])

    # F-01 (CRITICAL): 1-step causal leakage fixed in online_conformal_calibrate & TimeSeriesDiscoveryWorkflow
    c_res = online_conformal_calibrate(
        [[0.0], [0.0]], [10, 11], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 999.0], [999.0, 999.0]],
        horizon=2, gap=0, alpha=0.10, policy="aci", feedback_delay=0,
    )
    # Only y[10] (target_idx=10, fb_at=11) is causally available at origin=11; y[11]=999.0 (fb_at=12) MUST NOT leak!
    assert c_res["feedback_updates_applied"] == 1 and c_res["q_by_horizon"] == [0.0, 0.0]

    # F-02: protected path bypass via ../ and // blocked
    assert is_protected_path("src/amde_v8/../amde_v75/core.py") is True
    assert is_protected_path("src//amde_v75/core.py") is True
    forged = EvolutionProposal("e", "b", "h", ["src/amde_v75/core.py"], {}, {}, "rv", False, False, True, "READY_FOR_REVIEW", "2026-01-01T00:00:00Z")
    with pytest.raises(SecurityBoundaryError):
        ControlledSelfEvolution(tmp_path / "evo").check_apply_allowed(forged, human_approved=False)

    # F-06 & F-10: HybridRecommender NaN & duplicate averaging; evaluate_query_groups mismatch
    with pytest.raises(ValidationError):
        HybridRecommender().fit([("u1", "i1", float("nan")), ("u2", "i2", 1.0)])
    hr = HybridRecommender().fit([("u1", "i1", 1.0), ("u1", "i1", 5.0), ("u2", "i2", 1.0)])
    assert math.isclose(hr.global_mean_, 2.0, abs_tol=1e-9)
    with pytest.raises(ValidationError):
        evaluate_query_groups([0, 1], [1.0], [1.0])

    # F-14: VOI guards
    with pytest.raises(ValidationError):
        assess_calibration([0.5] * 12, [1] * 11)
    with pytest.raises(ValidationError):
        ValueOfInformationEngine().select_next([], remaining_budget_ms=float("nan"))
    dup_c = ExperimentCandidateVOI("x", "h", "p", 0.5, False, 1.0, 1.0, 1.0)
    with pytest.raises(ValidationError, match="Duplicate"):
        evaluate_voi_policies([dup_c, dup_c], {"x": 1.0}, budget_ms=10.0)

    # H-16: 4D checkpoint binding mismatch rejected
    vol1 = [[[[1.0, 2.0], [3.0, 4.0]]], [[[2.0, 3.0], [4.0, 5.0]]]]
    vol2 = [[[[9.0, 8.0], [7.0, 6.0]]], [[[5.0, 4.0], [3.0, 2.0]]]]
    ck = tmp_path / "ck4d.json"
    analyze_spatiotemporal_4d(vol1, checkpoint_path=ck)
    with pytest.raises(ValidationError, match="binding mismatch"):
        analyze_spatiotemporal_4d(vol2, checkpoint_path=ck)

    # H-21 / H-22 / H-28
    with pytest.raises(ValidationError):
        ConstraintSpec(max_memory_mb=float("nan")).validate()
    with pytest.raises(ValidationError):
        BudgetSpec(time_budget_s=float("inf")).validate()
    with pytest.raises(ValidationError):
        UniversalTaskSpec("t", TaskFamily.MULTIMODAL, "multimodal", ObjectiveSpec("acc", "maximize"), input_schema={"modalities": "ab"}).validate()
    with pytest.raises(ValidationError):
        build_logistic_regression(c_value=float("nan"))
    with pytest.raises(ValidationError):
        TfidfVectorizerLite(max_features=0).fit(["hello"])
    with pytest.raises(ValidationError):
        retrieve_documents("hi", ["hello"], top_k=0)


def test_p1_all_three_domain_packs_emit_cli_replayable_receipts(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(42)

    # 1. Ranking
    Xr = rng.normal(size=(160, 4))
    yr = [1.0 if r[0] > 0 else 0.0 for r in Xr]
    qr = [f"q{i // 8}" for i in range(160)]
    ws_rk = tmp_path / "rk"
    rk_rep = RankingDiscoveryWorkflow(ws_rk).run(Xr, yr, qr, k=5, n_splits=4, run_id="rk-rcpt", seed=42)
    assert rk_rep.status == "COMPLETED" and rk_rep.verification_status == "VERIFIED"
    assert rk_rep.verification_receipt is not None and rk_rep.verification_receipt["schema_version"] == "amde.verification_receipt/1.0"
    assert cli_main(["replay", "--ws", str(ws_rk), "--bundle", rk_rep.report_artifact_sha256]) == 0
    rk_out = json.loads(capsys.readouterr().out)
    assert rk_out["verified"] is True and rk_out["receipt_check"]["valid"] is True

    # 2. Survival
    Xs = rng.normal(size=(120, 4))
    ts = rng.exponential(np.exp(-0.5 * Xs[:, 0]) * 5.0) + 0.05
    ev = (rng.uniform(size=120) < 0.75).astype(np.int64)
    ws_sv = tmp_path / "sv"
    sv_rep = SurvivalDiscoveryWorkflow(ws_sv).run(Xs, ts, ev, run_id="sv-rcpt", n_splits=3, seed=42)
    assert sv_rep.status == "COMPLETED" and sv_rep.verification_status == "VERIFIED"
    assert sv_rep.verification_receipt is not None and sv_rep.verification_receipt["schema_version"] == "amde.verification_receipt/1.0"
    assert cli_main(["replay", "--ws", str(ws_sv), "--bundle", sv_rep.report_artifact_sha256]) == 0
    sv_out = json.loads(capsys.readouterr().out)
    assert sv_out["verified"] is True and sv_out["receipt_check"]["valid"] is True

    # 3. Time Series (raw missingness preserved + receipt replay verified)
    y_ts = [10.0 + 0.1 * i + 2.0 * math.sin(2.0 * math.pi * i / 7.0) for i in range(64)]
    y_ts[10] = float("nan")
    ws_ts = tmp_path / "ts"
    ts_rep = TimeSeriesDiscoveryWorkflow(ws_ts).run(
        y_ts, TemporalTaskContract("y", horizon=4, context_window=16, season=7, gap=1),
        enable_tree_lag=False, run_id="ts-rcpt",
    )
    assert ts_rep.status == "COMPLETED" and ts_rep.verification_status == "VERIFIED"
    assert ts_rep.verification_receipt is not None and ts_rep.verification_receipt["schema_version"] == "amde.verification_receipt/1.0"
    assert cli_main(["replay", "--ws", str(ws_ts), "--bundle", ts_rep.report_artifact_sha256]) == 0
    ts_out = json.loads(capsys.readouterr().out)
    assert ts_out["verified"] is True and ts_out["receipt_check"]["valid"] is True


def test_reviewer_i_round4_regressions(tmp_path: Path, capsys) -> None:
    import sqlite3
    from amde.aim_ultra.contracts import AuthorityRole
    from amde.aim_ultra.ledger_wal import WalEventLedger as AimWalEventLedger
    from amde_v75.classic import assert_zero_duplicate_leakage
    from amde_v75.core import ValidationError, strict_json_dumps
    from amde_v75.data import ArtifactRegistry
    from amde_v75.ledger import WalEventLedger as V75WalEventLedger
    from amde_v8.evolution import is_protected_path
    from amde_v8.replay_contract import (
        TaskReplaySpec,
        TolerancePolicy,
        canonical_digest_sha256,
        default_environment_fingerprint,
        make_verification_receipt,
    )
    from amde_v8.time_series_pack import causal_impute_series, detect_causal_anomalies

    # R4-01: failed COMMIT must NOT advance anchor.json ahead of SQLite head.
    db_r4 = tmp_path / "r4_wal.sqlite3"
    with AimWalEventLedger(db_r4) as lw:
        lw.append("ev", {"i": 1}, actor_role=AuthorityRole.VERIFIER, event_id="e1")
        lw.export_anchor()
        orig_conn_cm = lw._connection

        class _FailCommitConn:
            def __init__(self, real):
                self._real = real

            @property
            def in_transaction(self):
                return self._real.in_transaction

            def execute(self, sql, *args):
                if isinstance(sql, str) and sql.strip().upper().startswith("COMMIT"):
                    raise sqlite3.OperationalError("injected commit failure")
                return self._real.execute(sql, *args)

        from contextlib import contextmanager

        @contextmanager
        def _wrapped():
            with orig_conn_cm() as real:
                yield _FailCommitConn(real)

        lw._connection = _wrapped
        with pytest.raises(sqlite3.OperationalError, match="injected commit failure"):
            lw.append("ev", {"i": 2}, actor_role=AuthorityRole.VERIFIER, event_id="e2")
        lw._connection = orig_conn_cm
        rec3 = lw.append("ev", {"i": 3}, actor_role=AuthorityRole.VERIFIER, event_id="e3")
        assert rec3["seq"] == 2
        chk = lw.verify_chain_streaming(require_anchor=True)
        assert chk["valid"] is True and chk["anchor_verified"] is True

    # R4-03: bool rejected in causal_impute_series & anomaly_labels; distinct raw_series hashes.
    with pytest.raises(ValidationError):
        causal_impute_series([1.0, True, 2.0])
    with pytest.raises(ValidationError):
        detect_causal_anomalies([1.0] * 10, window=4, labels=[False] * 10)
    digests = set()
    for tag, bad_v in [("none", None), ("nan", float("nan")), ("pinf", float("inf")), ("ninf", float("-inf"))]:
        y = [10.0 + 0.1 * i + 2.0 * math.sin(2.0 * math.pi * i / 7.0) for i in range(64)]
        y[10] = bad_v
        rep = TimeSeriesDiscoveryWorkflow(tmp_path / f"ts_{tag}").run(
            y, TemporalTaskContract("y", horizon=4, context_window=16, season=7, gap=1),
            enable_tree_lag=False, run_id=f"ts-{tag}",
        )
        digests.add(rep.replay_spec["input_digest_sha256"])
    assert len(digests) == 4

    # R4-04: >2**53 int precision & >float64_max int fallback without OverflowError.
    assert_zero_duplicate_leakage([[2**53]], [[2**53 + 1]])
    assert_zero_duplicate_leakage([[10**400]], [[10**400 + 1]])

    # R4-06: mixed int/str query_ids produce distinct input_digest_sha256.
    rng = np.random.default_rng(7)
    Xr = rng.normal(size=(40, 3))
    yr = [1.0 if r[0] > 0 else 0.0 for r in Xr]
    q_mixed = [1 if i < 10 else ("1" if i < 20 else ("2" if i < 30 else "3")) for i in range(40)]
    q_str = [str(q) for q in q_mixed]
    rk_mix = RankingDiscoveryWorkflow(tmp_path / "rk_mix").run(Xr, yr, q_mixed, k=3, n_splits=2, run_id="rk-m", seed=7)
    rk_str = RankingDiscoveryWorkflow(tmp_path / "rk_str").run(Xr, yr, q_str, k=3, n_splits=2, run_id="rk-s", seed=7)
    assert rk_mix.replay_spec["input_digest_sha256"] != rk_str.replay_spec["input_digest_sha256"]

    # R4-08: Windows drive-letter absolute path rejected.
    assert is_protected_path("C:/Windows/System32/cmd.exe") is True
    assert is_protected_path("D:\\secrets\\key.pem") is True

    # R4-09: Survival LOCO skips cohort split with <6 training rows cleanly.
    Xs = rng.normal(size=(14, 3))
    ts = rng.exponential(2.0, size=14) + 0.1
    ev = np.array([1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1], dtype=np.int64)
    cohorts = ["A"] * 9 + ["B"] * 5
    sv_rep = SurvivalDiscoveryWorkflow(tmp_path / "sv_small").run(Xs, ts, ev, cohorts=cohorts, n_splits=2, run_id="sv-sm", seed=7)
    assert sv_rep.verification_status == "VERIFIED"

    # CLI replay --bundle must reject hash-consistent REJECTED receipt.
    ws_rej = tmp_path / "ws_rej"
    reg = ArtifactRegistry(ws_rej / "cas")
    spec = TaskReplaySpec(
        orchestrator_id="test", task_id="t", objective="acc", adapter_id="a", adapter_version="1",
        input_digest_sha256="0" * 64, preprocessing_spec={}, split_spec={}, seed=1, resource_budget={},
        search_space={}, constraints={}, environment_fingerprint=default_environment_fingerprint(),
        output_contract={"metric_id": "acc", "direction": "maximize"}, tolerance_policy=TolerancePolicy(mode="exact", abs_tol=0.0, rel_tol=0.0),
    )
    plan_sha = reg.put_bytes(strict_json_dumps({"dataset_sha256": "0" * 64}).encode("utf-8"))
    rec_rej = make_verification_receipt(
        receipt_id="rej1", spec=spec, candidate_id="c", candidate_digest_sha256=canonical_digest_sha256({"c": 1}),
        artifact_digest_sha256=plan_sha, verifier_id="v", verifier_version="1", verdict="REJECTED",
        reported_metric=0.9, replayed_metric=0.5, abs_diff=0.4, within_tolerance=False, checks=[{"ok": False}], reason="mismatch",
    )
    rep_sha = reg.put_bytes(strict_json_dumps({
        "run_id": "r", "dataset_sha256": "0" * 64, "plan_artifact_sha256": plan_sha,
        "replay_spec": spec.to_dict(), "verification_receipt": rec_rej.to_dict(),
    }).encode("utf-8"))
    with V75WalEventLedger(ws_rej / "ledger.sqlite3") as v75_l:
        v75_l.append("e1", "ev", {"ok": True}, actor="system")
    assert cli_main(["replay", "--ws", str(ws_rej), "--bundle", rep_sha]) == 2
    out_rej = json.loads(capsys.readouterr().out)
    assert out_rej["verified"] is False and out_rej["receipt_check"]["valid"] is False


def test_reviewer_i_round4_materialize_symlink_handling(tmp_path: Path) -> None:
    require_symlink("R4-02 _materialize_verified_files symlink parent vs dest handling")
    from amde.aim_ultra.contracts import ContractValidationError
    from amde.aim_ultra.providers.connectors import _materialize_verified_files

    # R4-02: OS-level symlink parent allowed, raw_dest symlink rejected.
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)
    rec = _materialize_verified_files(
        provider="test",
        target_ref="t1",
        dest_dir=sym_parent / "sub",
        files_payload={"a.txt": b"ok"},
    )
    assert (sym_parent / "sub" / "a.txt").read_bytes() == b"ok" and "a.txt" in rec.files_sha256
    sym_dest = tmp_path / "sym_dest"
    sym_dest.symlink_to(real_parent)
    with pytest.raises(ContractValidationError, match="symlink"):
        _materialize_verified_files(provider="test", target_ref="t1", dest_dir=sym_dest, files_payload={"a.txt": b"ok"})
