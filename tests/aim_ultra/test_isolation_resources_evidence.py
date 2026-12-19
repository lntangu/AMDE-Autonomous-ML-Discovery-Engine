"""Tests for resource controller, environment scrubbing, isolated worker, ArtifactStore, EventLedger, and Replay."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from amde.aim_ultra.contracts import (
    AuthorityRole,
    BrokenChainError,
    IpcValidationError,
    ReplayOutcome,
    ResourceBudget,
    ResourceLimitError,
    TamperDetectedError,
    sha256_canonical,
)
from amde.aim_ultra.evidence import (
    AppendOnlyEventLedger,
    ArtifactStore,
    ReplayManifest,
    capture_minimal_environment,
    replay_and_verify_bundle,
    verify_evidence_bundle_files,
    write_evidence_bundle,
)
from amde.aim_ultra.ir import make_sgd_program, negotiate_backend
from amde.aim_ultra.isolation import (
    get_isolation_capabilities,
    run_bounded_subprocess_command,
    run_isolated_candidate_worker,
)
from amde.aim_ultra.resources import (
    CentralResourceController,
    THREAD_LIMIT_ENV_VARS,
    probe_host_resources,
    scrub_environment,
)


def test_scrub_environment_caps_all_thread_pools_and_strips_secrets() -> None:
    dirty = {
        "PATH": os.environ.get("PATH", ""),
        "OPENAI_API_KEY": "sk-secret",
        "GITHUB_TOKEN": "ghp-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "MY_PASSWORD": "pw",
        "RAYON_NUM_THREADS": "64",
        "VECLIB_MAXIMUM_THREADS": "16",
        "HTTP_PROXY": "http://proxy.invalid:8080",
    }
    clean = scrub_environment(dirty, worker_threads=1, allow_gpu=False, allow_network=False)
    for secret in ("OPENAI_API_KEY", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY", "MY_PASSWORD", "HTTP_PROXY"):
        assert secret not in clean
    for var in THREAD_LIMIT_ENV_VARS:
        assert clean[var] == "1"
    assert clean["CUDA_VISIBLE_DEVICES"] == ""
    assert clean["HF_HUB_OFFLINE"] == "1"
    assert clean["TRANSFORMERS_OFFLINE"] == "1"


def test_central_resource_controller_enforces_shared_budgets(tmp_path: Path) -> None:
    budget = ResourceBudget(
        max_logical_threads=2,
        worker_threads=1,
        max_processes=1,
        max_disk_mib=10.0,
        max_api_tokens=100,
        max_cost_usd=0.5,
        allow_gpu=False,
    )
    ctrl = CentralResourceController(budget, disk_root=tmp_path)
    host = probe_host_resources(tmp_path)
    assert host.logical_cpus >= 1 and host.total_ram_gib > 0.0
    assert host.gpu_vram_total_mib is None  # Never fabricated without GPU probe

    with ctrl.reserve("comp_a", threads=2, processes=1, disk_mib=5.0, api_tokens=60, cost_usd=0.25):
        with pytest.raises(ResourceLimitError):
            with ctrl.reserve("comp_b", threads=1):
                pass
        with pytest.raises(ResourceLimitError):
            with ctrl.reserve("comp_c", threads=0, processes=1):
                pass
    # After release, reservations return cleanly
    with ctrl.reserve("comp_d", threads=1, api_tokens=40, cost_usd=0.25):
        pass
    # Cumulative token/cost exhausted
    with pytest.raises(ResourceLimitError):
        with ctrl.reserve("comp_e", threads=0, api_tokens=1):
            pass
    with pytest.raises(ResourceLimitError):
        with ctrl.reserve("comp_f", threads=0, require_gpu=True):
            pass
    totals = ctrl.snapshot_totals()
    assert totals["leases_granted"] == 2
    assert totals["leases_rejected"] == 4
    assert totals["active_threads"] == 0
    assert totals["active_processes"] == 0
    assert totals["peak_rss_mib"] is None  # Honest: no snapshot recorded yet!


def test_isolated_worker_ping_env_isolation_and_honest_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    caps = get_isolation_capabilities()
    assert caps["hostile_native_code_sandbox"] is False
    assert caps["kernel_network_namespace_block"] is False
    if os.name == "nt":
        assert caps["job_object_hard_rss_limit"] is False
        assert caps["job_object_commit_limit"] is True

    monkeypatch.setenv("OPENAI_API_KEY", "should-be-scrubbed")
    monkeypatch.setenv("REDIS_URL", "redis://secret-host:6379")
    monkeypatch.setenv("RAYON_NUM_THREADS", "32")
    res = run_isolated_candidate_worker(
        {"action": "ping"},
        budget=ResourceBudget(max_wall_seconds=15.0, max_commit_mib=1024.0),
        work_base_dir=tmp_path,
    )
    assert res.ok, res.error
    assert res.response is not None
    assert res.response["env_secret_present"] is False
    assert res.response["torch_loaded"] is False
    assert res.response["sklearn_loaded"] is False
    assert res.temp_dir_cleaned is True
    assert res.orphan_pids_after_exit == ()
    assert res.resource_snapshot.peak_rss_mib is not None
    if os.name == "nt":
        assert res.resource_snapshot.job_object_assigned is True
        assert res.resource_snapshot.peak_commit_mib is not None

    # IPC byte limit check
    with pytest.raises(IpcValidationError):
        run_isolated_candidate_worker(
            {"action": "ping", "pad": "x" * 2048},
            budget=ResourceBudget(max_ipc_bytes=1024),
        )


def test_bounded_subprocess_timeout_cancellation_and_cleanup() -> None:
    res = run_bounded_subprocess_command(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_s=0.6,
    )
    assert res["timed_out"] is True
    assert res["wall_seconds"] < 8.0
    assert res["pid_alive_after"] is False


def test_artifact_store_security_recovery_and_tamper_detection(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    digest = store.put_json({"hello": "aim_ultra", "n": 42})
    assert store.get_json(digest) == {"hello": "aim_ultra", "n": 42}

    # Named file immutability + path traversal / ADS / NUL / reserved names
    store.put_named_file("reports/run1.json", b'{"ok":true}\n')
    with pytest.raises(TamperDetectedError):
        store.put_named_file("reports/run1.json", b'{"ok":false}\n')
    for bad in ("../escape.txt", "a/../../b", "/abs.txt", "CON.txt", "nul", "file:stream", "a\x00b"):
        with pytest.raises(TamperDetectedError):
            store.put_named_file(bad, b"x")

    # Staging crash recovery
    orphan = store.staging_dir / ".tmp_aim_orphaned.part"
    orphan.write_bytes(b"half-written")
    assert store.recover_staging() == 1
    assert not orphan.exists()

    # Corrupt blob bytes -> tamper detected! (runs unconditionally even if symlinks blocked on Windows)
    blob = store.blobs_dir / digest[:2] / digest
    blob.write_bytes(b'{"tampered":true}')
    with pytest.raises(TamperDetectedError):
        store.get_json(digest)
    ok, bad_list = store.verify_all()
    assert not ok and len(bad_list) == 1


def test_artifact_store_symlink_guard(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store_sym")
    link_path = store.root_dir / "named" / "sym_escape"
    link_path.parent.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "outside.txt"
    target.write_text("secret", encoding="utf-8")
    try:
        link_path.symlink_to(target)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("BLOCKED_PLATFORM: WinError 1314 (SeCreateSymbolicLinkPrivilege unavailable)")
        raise
    with pytest.raises(TamperDetectedError):
        store.put_named_file("sym_escape", b"evil")
    link_path.unlink()


def test_event_ledger_chain_anchor_tamper_and_partial_tail_recovery(tmp_path: Path) -> None:
    ledger = AppendOnlyEventLedger(tmp_path / "events.jsonl")
    e1 = ledger.append("EVT_A", {"v": 1}, actor_role=AuthorityRole.VERIFIER)
    e2 = ledger.append("EVT_B", {"v": 2}, actor_role=AuthorityRole.VERIFIER)
    assert e1["seq"] == 1 and e2["seq"] == 2
    assert e2["prev_sha256"] == e1["event_sha256"]
    assert ledger.verify_chain(require_anchor=True)["valid"] is True
    assert ledger.contains_event(2, e2["event_sha256"]) is True
    assert ledger.contains_event(2, "f" * 64) is False

    # Simulate partial crash tail -> recover quarantines corrupt bytes cleanly!
    with ledger.ledger_path.open("a", encoding="utf-8") as fh:
        fh.write('{"seq":3,"partial')
    with pytest.raises(BrokenChainError):
        ledger.verify_chain(require_anchor=True)
    rec = ledger.recover_partial_tail()
    assert rec["recovered"] is True and rec["retained_rows"] == 2
    assert Path(rec["quarantine_file"]).exists()
    assert ledger.verify_chain(require_anchor=True)["valid"] is True

    # Simulate middle-line tamper -> detected!
    txt = ledger.ledger_path.read_text(encoding="utf-8").replace('"v":1', '"v":9')
    ledger.ledger_path.write_text(txt, encoding="utf-8")
    with pytest.raises(BrokenChainError):
        ledger.verify_chain(require_anchor=True)


def test_evidence_bundle_and_replay_match_and_tamper(tmp_path: Path) -> None:
    prog = make_sgd_program()
    backend_rec, _ = negotiate_backend("compiled_numpy")
    res = run_isolated_candidate_worker(
        {
            "action": "eval_quad",
            "program": prog.to_dict(include_metadata=False),
            "backend": "compiled_numpy",
            "weights": [1.0, 2.0, 4.0],
            "target": [0.0, 0.0, 0.0],
            "x0": [1.0, -1.0, 0.5],
            "steps": 5,
            "lr": 0.1,
        }
    )
    assert res.ok and res.response is not None
    final_loss = float(res.response["final_loss"])
    final_x = tuple(float(v) for v in res.response["final_x"])
    expected_sha = sha256_canonical(
        {"program_hash": prog.structural_hash(), "final_loss": round(final_loss, 12), "final_x": [round(v, 12) for v in final_x]}
    )
    rm = ReplayManifest(
        bundle_id="b1",
        kind="discovery_rollout",
        program_dict=prog.to_dict(include_metadata=False),
        task_spec={"weights": [1.0, 2.0, 4.0], "target": [0.0, 0.0, 0.0], "x0": [1.0, -1.0, 0.5]},
        backend=backend_rec,
        seed=42,
        steps=5,
        lr=0.1,
        expected_final_loss=final_loss,
        expected_final_x=final_x,
        expected_result_sha256=expected_sha,
        reproduction_command="pytest tests/aim_ultra/test_isolation_resources_evidence.py",
        environment=capture_minimal_environment(),
    )
    bdir = tmp_path / "bundle_ok"
    write_evidence_bundle(bdir, bundle_id="b1", manifest={"ok": True}, replay_manifest=rm)
    assert verify_evidence_bundle_files(bdir)[0] is True
    rep = replay_and_verify_bundle(bdir)
    assert rep.outcome == ReplayOutcome.VERIFIED_MATCH
    assert rep.max_abs_diff is not None and rep.max_abs_diff < 1e-12

    # Tamper manifest -> replay catches DIGEST_MISMATCH!
    (bdir / "manifest.json").write_text('{"ok":false}\n', encoding="utf-8")
    rep_bad = replay_and_verify_bundle(bdir)
    assert rep_bad.outcome == ReplayOutcome.DIGEST_MISMATCH
