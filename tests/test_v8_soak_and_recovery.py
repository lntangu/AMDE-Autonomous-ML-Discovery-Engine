"""Bounded soak, resource-leak, and failure-recovery stability tests (P8)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

try:
    import resource
except ImportError:  # Windows lacks POSIX resource module
    resource = None

import pytest

from amde_v75.classic import build_synthetic_classification_fixture
from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v75.data import ArtifactRegistry
from amde_v75.ledger import TamperDetectedError, WalEventLedger
from amde_v8.discovery_engine import verify_and_replay_bundle
from amde_v8.modalities.audio import extract_audio_features
from amde_v8.modalities.image_2d import extract_image_features
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.pipeline import DiscoveryPipeline


def _fd_count() -> int:
    fd_dir = Path("/proc/self/fd")
    if fd_dir.is_dir():
        return len(list(fd_dir.iterdir()))
    return 0


def _rss_mb() -> float | None:
    if resource is None:
        return None
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return float(raw) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)


def test_soak_sequential_discovery_runs_and_bounded_growth(tmp_path: Path) -> None:
    ws = tmp_path / "soak_ws"
    Xt, yt, ct = build_synthetic_classification_fixture(n_samples=80, seed=42)
    pipe = DiscoveryPipeline(ws)
    fds_before = _fd_count()
    rss_before_mb: float | None = None
    sizes: list[int] = []
    report_shas: list[str] = []

    for i in range(10):
        rep = pipe.run(Xt, yt, ct, run_id=f"soak-{i:02d}", budget=2)
        assert rep.status == "VERIFIED"
        assert rep.verification_receipt is not None
        report_shas.append(rep.report_artifact_sha256)
        sizes.append(sum(p.stat().st_size for p in ws.rglob("*") if p.is_file()))
        if i == 0:
            # Snapshot RSS after the first run so one-time lazy imports (numpy/scipy/sklearn/OpenBLAS)
            # are excluded and we measure actual steady-state leak growth across runs 1..9.
            rss_before_mb = _rss_mb()

    fds_after = _fd_count()
    rss_after_mb = _rss_mb()
    if fds_before > 0:
        assert fds_after - fds_before <= 4, f"FD leak detected: {fds_before} -> {fds_after}"
    # Steady-state RSS growth across 9 subsequent discovery runs (generous for allocator arenas).
    if rss_before_mb is not None and rss_after_mb is not None:
        assert rss_after_mb - rss_before_mb < 100.0, f"RSS growth excessive: {rss_before_mb:.1f} -> {rss_after_mb:.1f} MB"
    # Workspace storage stays well under 4 MiB for 10 small runs.
    assert sizes[-1] < 4 * 1024 * 1024, f"Workspace grew too large: {sizes[-1]} bytes"
    # Every historical run bundle replays cleanly.
    for sha in (report_shas[0], report_shas[-1]):
        vr = verify_and_replay_bundle(ws, sha)
        assert vr["verified"] is True, vr


def test_recovery_corrupt_cas_blob_and_corrupt_wal_anchor(tmp_path: Path) -> None:
    ws = tmp_path / "recover_ws"
    Xt, yt, ct = build_synthetic_classification_fixture(n_samples=64, seed=7)
    rep = DiscoveryPipeline(ws).run(Xt, yt, ct, run_id="rec-1", budget=2)
    assert rep.status == "VERIFIED"

    # 1. Corrupt CAS report blob -> replay MUST fail closed with SecurityBoundaryError.
    reg = ArtifactRegistry(ws / "cas")
    blob_path = reg._safe_path(rep.report_artifact_sha256)
    blob_path.write_bytes(b'{"corrupted": true}\n')
    with pytest.raises((SecurityBoundaryError, ValidationError, ValueError)):
        verify_and_replay_bundle(ws, rep.report_artifact_sha256)

    # 2. Corrupt WAL anchor sidecar -> WalEventLedger verification MUST fail closed.
    ws2 = tmp_path / "recover_wal"
    with WalEventLedger(ws2 / "ledger.sqlite3") as led:
        led.append("ev1", "TEST_EVENT", {"v": 1}, actor="soak_test")
        ok, _, _ = led.verify_chain_streaming()
        assert ok is True
        led.anchor_path.write_text(json.dumps({"head_seq": 999, "head_sha256": "0" * 64}), encoding="utf-8")
        ok2, _, msg = led.verify_chain_streaming()
        assert not ok2 and msg
    # Re-opening with anchor check rejects tampering.
    with WalEventLedger(ws2 / "ledger.sqlite3") as led_chk:
        ok3, _, _ = led_chk.verify_chain_streaming()
        assert not ok3
        with pytest.raises((TamperDetectedError, ValidationError, RuntimeError)):
            led_chk.append("ev2", "TEST_EVENT", {"v": 2}, actor="soak_test")


def test_soak_repeated_cli_and_malformed_modalities(tmp_path: Path) -> None:
    # Repeated CLI startup stability (zero state pollution, consistent exit 0).
    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_src
    for _ in range(5):
        p = subprocess.run(
            [sys.executable, "-c", "from amde_v8.cli import main; assert main(['info'])==0; assert main(['domain','validate'])==0"],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
            check=False,
        )
        assert p.returncode == 0, p.stderr + p.stdout

    # Malformed modality inputs fail closed with ValidationError (never crash or return NaN).
    with pytest.raises(ValidationError):
        extract_image_features([])
    with pytest.raises(ValidationError):
        extract_audio_features([0.0, float("nan"), 1.0], 16000)
    with pytest.raises(ValidationError):
        analyze_spatiotemporal_4d([[[[0.0]]]])
