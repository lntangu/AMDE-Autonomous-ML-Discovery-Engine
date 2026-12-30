"""Round 6 Final Release Closure regression tests (zero eager heavy-ML imports)."""

from __future__ import annotations

from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pytest
from tests._symlink_support import require_symlink

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v75.ledger import WalEventLedger
from amde_v8.artifact_signing import generate_ed25519_keypair, sign_artifact_bytes, verify_artifact_signature
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.distributed import (
    BackendUnavailableError,
    LocalCasObjectStore,
    LocalPartitionedWalLog,
    ObjectStoreProtocol,
    RedisQueueAdapter,
    S3ObjectStoreAdapter,
    WorkerResultArtifact,
)
from amde_v8.domain_packs import LoadedDomainPack
from amde_v8.modalities.audio import classify_audio, extract_audio_features, read_wav_mono
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d


def _make_worker_art(
    task_id: str,
    partition_id: str,
    seq: int,
    head: str,
    dig: str,
    *,
    attempt: int = 1,
) -> WorkerResultArtifact:
    return WorkerResultArtifact(
        task_id=task_id,
        worker_id="w0",
        partition_id=partition_id,
        attempt=attempt,
        parent_head_seq=seq,
        parent_head_sha256=head,
        input_payload_sha256=dig,
        result_artifact_sha256=dig,
        status="OK",
        metrics={},
        elapsed_ms=0.1,
        created_at="2026-12-27T00:00:00Z",
    )


def test_round6_lazy_imports_clean() -> None:
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.distributed, amde_v8.modalities.audio, "
            "amde_v8.modalities.spatiotemporal_4d, amde_v8.domain_packs, amde_v8.artifact_signing; "
            "bad=[m for m in ('numpy','scipy','sklearn','torch','lightgbm','pandas','psutil','cryptography') if m in sys.modules]; "
            "assert not bad, bad; print('OK')",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert res.stdout.strip() == "OK"


def test_distributed_tail_prev_sha_tamper_watermark_verify_and_adapters(tmp_path: Path) -> None:
    store = LocalCasObjectStore(tmp_path / "cas")
    dig, _ = store.put_if_absent(b'{"r6":1}')
    log = LocalPartitionedWalLog(tmp_path / "wal")
    seq, head = log.get_head("coordinator")

    # Commit 3 tasks and confirm verify_all checks synced dedup watermark.
    for k in range(3):
        out = log.commit_worker_result(_make_worker_art(f"t{k}", "p0", seq, head, dig), object_store=store)
        assert out["status"] == "COMMITTED"
        seq, head = out["coordinator_head_seq"], out["coordinator_head_sha256"]

    ver = log.verify_all()
    assert ver["ok"] is True
    assert ver["dedup_watermark"] == {"ok": True, "seq": 3, "msg": "SYNCED"}

    # Crash between shard write and coordinator write: pre-append shard deterministically, then commit retries cleanly!
    art_retry = _make_worker_art("t3", "p0", seq, head, dig)
    shard_payload = {
        "task_id": art_retry.task_id,
        "partition_id": art_retry.partition_id,
        "attempt": art_retry.attempt,
        "input_payload_sha256": art_retry.input_payload_sha256,
        "result_artifact_sha256": art_retry.result_artifact_sha256,
        "status": art_retry.status,
    }
    with WalEventLedger(log.partition_db_path("p0")) as p_led:
        p_led.append(art_retry.event_id(), "WORKER_RESULT_RECORDED", shard_payload, actor="amde_v8.coordinator")
    out_retry = log.commit_worker_result(art_retry, object_store=store)
    assert out_retry["status"] == "COMMITTED"
    seq, head = out_retry["coordinator_head_seq"], out_retry["coordinator_head_sha256"]

    # Append an external coordinator event directly so dedup watermark is behind; verify_all stays ok=True w/ BEHIND note.
    with WalEventLedger(log.coordinator_db) as coord:
        coord.append("ext_ev_5", "COORDINATOR_COMMIT", {"n": 5}, actor="ext")
        seq, head = coord.fast_head()
    assert log.verify_all()["dedup_watermark"]["msg"].startswith("BEHIND_CATCHUP_PENDING:")

    # R-02a: corrupt behind watermark SHA -> verify_all fails closed!
    with closing(sqlite3.connect(str(log.dedup_db))) as conn, conn:
        orig_wm = conn.execute("SELECT last_reconciled_sha256 FROM dedup_meta WHERE id = 1").fetchone()[0]
        conn.execute("UPDATE dedup_meta SET last_reconciled_sha256 = ? WHERE id = 1", ("e" * 64,))
    ver_div = log.verify_all()
    assert ver_div["ok"] is False and "WATERMARK_DIVERGED_AT" in ver_div["dedup_watermark"]["msg"]
    with closing(sqlite3.connect(str(log.dedup_db))) as conn, conn:
        conn.execute("UPDATE dedup_meta SET last_reconciled_seq = -5, last_reconciled_sha256 = ? WHERE id = 1", (orig_wm,))
    ver_neg = log.verify_all()
    assert ver_neg["ok"] is False and "WATERMARK_NEGATIVE" in ver_neg["dedup_watermark"]["msg"]
    with closing(sqlite3.connect(str(log.dedup_db))) as conn, conn:
        conn.execute("UPDATE dedup_meta SET last_reconciled_seq = 4, last_reconciled_sha256 = ? WHERE id = 1", (orig_wm,))

    # R-01: tamper tail row payload_json WITHOUT breaking prev_sha256/event_sha256 links -> fails closed!
    with closing(sqlite3.connect(str(log.coordinator_db))) as conn, conn:
        orig_pl = conn.execute("SELECT payload_json FROM events WHERE seq = 5").fetchone()[0]
        conn.execute("UPDATE events SET payload_json = ? WHERE seq = 5", ('{"task_id":"POISONED"}',))
    with pytest.raises(SecurityBoundaryError, match="event_sha256 content tampering"):
        log.commit_worker_result(_make_worker_art("t4", "p0", seq, head, dig), object_store=store)
    with closing(sqlite3.connect(str(log.coordinator_db))) as conn, conn:
        conn.execute("UPDATE events SET payload_json = ? WHERE seq = 5", (orig_pl,))

    # Tamper tail row prev_sha256 directly -> incremental reconciliation fails closed!
    with closing(sqlite3.connect(str(log.coordinator_db))) as conn, conn:
        conn.execute("UPDATE events SET prev_sha256 = ? WHERE seq = 5", ("f" * 64,))
    with pytest.raises(SecurityBoundaryError, match="prev_sha256 break"):
        log.commit_worker_result(_make_worker_art("t4", "p0", seq, head, dig), object_store=store)

    # Corrupt dedup watermark ahead of coordinator -> verify_all fails closed!
    with closing(sqlite3.connect(str(log.dedup_db))) as conn, conn:
        conn.execute("UPDATE dedup_meta SET last_reconciled_seq = 99 WHERE id = 1")
    ver_bad = log.verify_all()
    assert ver_bad["ok"] is False
    assert ver_bad["dedup_watermark"]["ok"] is False
    assert "WATERMARK_AHEAD" in ver_bad["dedup_watermark"]["msg"]

    # R-02 unlinked dedup_db reports NO_WATERMARK_REBUILD_PENDING (not EMPTY).
    log.dedup_db.unlink()
    assert log.verify_all()["dedup_watermark"]["msg"].startswith("NO_WATERMARK_REBUILD_PENDING:")

    # R-04: optional external backends satisfy protocol and fail closed cleanly.
    s3 = S3ObjectStoreAdapter()
    assert isinstance(s3, ObjectStoreProtocol)
    with pytest.raises(BackendUnavailableError):
        RedisQueueAdapter().execute({"task": "x"})
    with pytest.raises(BackendUnavailableError):
        s3.put_bytes(b"abc")
    with pytest.raises(BackendUnavailableError):
        s3.get_bytes("0" * 64)
    with pytest.raises(BackendUnavailableError):
        s3.exists("0" * 64)
    with pytest.raises(BackendUnavailableError):
        log.commit_worker_result(_make_worker_art("t9", "p0", seq, head, dig), object_store=s3)


def test_audio_multiframe_late_signal_symlink_and_empty_validation(tmp_path: Path) -> None:
    sr = 16000
    n = 16000  # 1 second clip (old code only inspected first 128 samples = 8 ms!)
    silence = [0.0] * n
    late_tone = [0.0] * 10000 + [0.8 * math.sin(2.0 * math.pi * 1000.0 * i / sr) for i in range(6000)]
    f_sil = extract_audio_features(silence, sr)
    f_late = extract_audio_features(late_tone, sr)
    assert len(f_sil) == len(f_late) == 13
    assert any(abs(a - b) > 0.05 for a, b in zip(f_sil, f_late, strict=True))

    # R-06: short transient burst at [300:1200] in 10,000-sample clip must NOT fall into dead gap!
    burst_10k = [0.0] * 300 + [0.8 * math.sin(2.0 * math.pi * 2000.0 * i / sr) for i in range(900)] + [0.0] * 8800
    f_burst = extract_audio_features(burst_10k, sr)
    assert f_burst[2] > 0.05  # spectral centroid non-zero
    assert any(b > 0.01 for b in f_burst[5:])  # band energy non-zero

    # R-09: empty test_clips with test_labels=[] must report NO_TEST_SAMPLES (not fake 0.0 accuracy).
    empty_res = classify_audio([silence], ["a"], [], sample_rate_hz=sr, test_labels=[])
    assert empty_res.metrics["metric_status"] == "NO_TEST_SAMPLES"
    assert "accuracy" not in empty_res.metrics

    with pytest.raises(ValidationError, match="non-empty"):
        classify_audio([], [], [silence], sample_rate_hz=sr)
    with pytest.raises(ValidationError, match="test_labels length"):
        classify_audio([silence], ["a"], [silence], sample_rate_hz=sr, test_labels=["a", "b"])


def test_audio_read_wav_rejects_symlinks(tmp_path: Path) -> None:
    require_symlink("read_wav_mono file and parent-dir symlink rejection")
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_wav = real_dir / "real.wav"
    real_wav.write_bytes(b"")
    link_wav = tmp_path / "link.wav"
    link_wav.symlink_to(real_wav)
    with pytest.raises(ValidationError, match="Symlink"):
        read_wav_mono(link_wav)
    # R-07: symlink parent dir rejected.
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_dir)
    with pytest.raises(ValidationError, match="Symlink"):
        read_wav_mono(link_dir / "real.wav")


def test_domain_pack_size_cap_and_4d_checkpoint_strict_json(tmp_path: Path) -> None:
    big = tmp_path / "domain_manifest.json"
    big.write_bytes(b"{" + b" " * (1024 * 1024 + 10) + b"}")
    with pytest.raises(SecurityBoundaryError, match="1 MiB"):
        LoadedDomainPack(big)
    # R-07: directory & symlink parent dir rejected on LoadedDomainPack and 4D checkpoint.
    dp_dir = tmp_path / "dp_dir"
    dp_dir.mkdir()
    with pytest.raises(SecurityBoundaryError, match="Non-regular"):
        LoadedDomainPack(dp_dir)
    if hasattr(os_mod := __import__("os"), "mkfifo"):
        fifo_p = tmp_path / "manifest.fifo"
        os_mod.mkfifo(str(fifo_p))
        with pytest.raises(SecurityBoundaryError, match="Non-regular"):
            LoadedDomainPack(fifo_p)
        with pytest.raises(ValidationError, match="Non-regular"):
            read_wav_mono(fifo_p)

    ck = tmp_path / "st4d.json"
    vol0 = [[[1.0, 2.0], [3.0, 4.0]]]
    vol1 = [[[5.0, 6.0], [7.0, 8.0]]]
    res = analyze_spatiotemporal_4d([vol0, vol1], checkpoint_path=ck)
    assert res.verified_independently is False
    ck_obj = json.loads(ck.read_text(encoding="utf-8"))
    assert ck_obj["next_t"] == 2
    assert len(ck_obj["energy_curve"]) == 2


def test_domain_pack_and_4d_checkpoint_reject_symlink_parent(tmp_path: Path) -> None:
    require_symlink("LoadedDomainPack and 4D checkpoint symlink-parent rejection")
    dp_dir = tmp_path / "dp_dir"
    dp_dir.mkdir()
    dp_link = tmp_path / "dp_link"
    dp_link.symlink_to(dp_dir)
    with pytest.raises(SecurityBoundaryError, match="Symlink"):
        LoadedDomainPack(dp_link / "domain_manifest.json")
    vol0 = [[[1.0, 2.0], [3.0, 4.0]]]
    vol1 = [[[5.0, 6.0], [7.0, 8.0]]]
    with pytest.raises(ValidationError, match="Symlink"):
        analyze_spatiotemporal_4d([vol0, vol1], checkpoint_path=dp_link / "st4d.json")


def test_signing_workflow_least_privilege_and_ed25519_dry_run() -> None:
    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "v8-supply-chain-sign-prototype.yml"
    txt = wf_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]
    except ModuleNotFoundError:
        yaml = None
    if yaml is not None:
        wf = yaml.safe_load(txt)
        assert wf["permissions"] == {"contents": "read"}
        on_block = wf.get("on") if "on" in wf else wf[True]
        assert on_block["workflow_dispatch"]["inputs"]["enable_sigstore_sign"]["default"] is False
        sign_job = wf["jobs"]["sign-keyless-sigstore-prototype"]
        assert sign_job["permissions"] == {"contents": "read", "id-token": "write"}
        assert sign_job["environment"] == "release-signing"
    else:
        assert "permissions:\n  contents: read\n" in txt
        assert "default: false" in txt
        assert "id-token: write" in txt
        assert "environment: release-signing" in txt
    for token in ("SOURCE_DATE_EPOCH", "pip_audit", "cargo audit", "SIGNING_DRY_RUN_VERIFIED", "sha256sum -c"):
        assert token in txt, f"Missing {token!r} in signing workflow"

    # Dry-run non-production Ed25519 sign + verify + tamper detection.
    pytest.importorskip("cryptography")
    payload = b"amde-round6-dry-run-manifest"
    priv, pub = generate_ed25519_keypair()
    env = sign_artifact_bytes(payload, priv, key_id="ephemeral-test", artifact_name="SHA256SUMS.txt")
    assert verify_artifact_signature(payload, env, pub)["signing_status"] == "ED25519_VERIFIED"
    assert verify_artifact_signature(payload + b"x", env, pub)["verified"] is False
    assert verify_artifact_signature(payload, None, pub)["signing_status"] == "UNSIGNED_SHA256_VERIFIED_ONLY"


def test_cli_end_to_end_user_workflow_and_non_contiguous_labels(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    n = 96
    X = rng.normal(size=(n, 4))
    logits = 2.0 * X[:, 0] - 1.5 * X[:, 1]
    y_raw = np.where(logits > 0.5, 10, np.where(logits < -0.5, -1, 5))

    # Backward-compatible API call (no categorical metadata) with non-contiguous labels [-1, 5, 10].
    rep = AdaptiveDiscoveryEngine(tmp_path / "nc_ws").discover_tabular(
        X[:72], y_raw[:72], X_test=X[72:], y_test=y_raw[72:],
        run_id="nc_labels", time_budget_s=15.0, seed=77, include_optional_gbdt=False,
    )
    assert rep.verification_status == "VERIFIED"

    # Executable CLI quickstart flow: csv -> discover -> replay --bundle -> info/doctor/capabilities/distributed-status.
    csv_p = tmp_path / "demo.csv"
    lines = ["f0,f1,f2,f3,target"]
    for i in range(60):
        tgt = 1 if X[i, 0] - 0.5 * X[i, 1] > 0 else 0
        lines.append(f"{X[i,0]:.6f},{X[i,1]:.6f},{X[i,2]:.6f},{X[i,3]:.6f},{tgt}")
    csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ws = tmp_path / "cli_ws"
    env_py = [sys.executable, "-m", "amde_v8.cli"]
    for cmd in (["info"], ["doctor"], ["capabilities"], ["distributed-status"]):
        r = subprocess.run(env_py + cmd, capture_output=True, text=True, check=True, timeout=30)
        assert json.loads(r.stdout)

    disc = subprocess.run(
        env_py + ["discover", "--csv", str(csv_p), "--target", "target", "--task", "classification", "--out", str(ws), "--run-id", "r6_cli"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    disc_out = json.loads(disc.stdout)
    assert disc_out.get("status") == "VERIFIED"
    bundle_sha = disc_out["report_artifact_sha256"]
    assert len(bundle_sha) == 64
    repl = subprocess.run(
        env_py + ["replay", "--ws", str(ws), "--bundle", bundle_sha],
        capture_output=True, text=True, check=True, timeout=30,
    )
    repl_out = json.loads(repl.stdout)
    assert repl_out.get("verified") is True
    assert repl_out["receipt_check"]["present"] is True
    assert repl_out["receipt_check"]["valid"] is True
    assert repl_out["receipt_check"]["verdict"] == "VERIFIED"
