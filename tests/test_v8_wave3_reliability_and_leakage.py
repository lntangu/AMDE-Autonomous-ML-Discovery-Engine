"""Regression tests for Wave 3 reliability, OOM/stdio safety, and zero-leakage fixes."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import wave

import pytest

from amde_v75.core import ValidationError
from amde_v75.resources import ResourceControllerV2
from amde_v8.modalities import cosine_sim, l2_normalize
from amde_v8.modalities.audio import read_wav_mono
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.time_series_pack import TemporalTaskContract, TimeSeriesDiscoveryWorkflow


def test_modalities_nonfinite_and_wav_cap_guards(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        l2_normalize([1.0, float("nan"), 0.0])
    with pytest.raises(ValidationError):
        l2_normalize([1.0, float("inf"), 0.0])
    with pytest.raises(ValidationError):
        cosine_sim([1.0, 0.0], [float("nan"), 1.0])
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]

    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(struct.pack("<100h", *([1000] * 100)))
    samples, sr = read_wav_mono(wav_path, max_bytes=1024)
    assert len(samples) == 100 and sr == 8000
    with pytest.raises(ValidationError):
        read_wav_mono(wav_path, max_bytes=100)


def test_spatiotemporal_4d_rejects_corrupt_checkpoint(tmp_path: Path) -> None:
    vols = [[[[1.0, 2.0], [3.0, 4.0]]], [[[2.0, 2.0], [3.0, 4.0]]]]
    ck = tmp_path / "ck.json"
    for bad in ("{not-json", "[]", json.dumps({"next_t": True, "flux_curve": [], "energy_curve": []}), json.dumps({"next_t": 2, "flux_curve": [0.1], "energy_curve": [1.0]}), json.dumps({"next_t": 9, "flux_curve": [], "energy_curve": []})):
        ck.write_text(bad, encoding="utf-8")
        with pytest.raises(ValidationError):
            analyze_spatiotemporal_4d(vols, checkpoint_path=ck)


def test_timeseries_workflow_rejects_single_origin(tmp_path: Path) -> None:
    wf = TimeSeriesDiscoveryWorkflow(tmp_path / "ts_ws")
    contract = TemporalTaskContract(target_name="y", horizon=4, context_window=10, gap=0)
    # len=14 => only one origin (s=10, target 10..13) -> must fail closed rather than in-sample eval!
    with pytest.raises(ValidationError, match=">= 2 rolling origins"):
        wf.run([float(i) for i in range(14)], contract, enable_tree_lag=False, run_id="ts-1o")


def test_resources_stdio_cap_truncates_safely() -> None:
    # Emit > 4 MiB stdout and confirm ResourceControllerV2 caps output cleanly without OOM/hang.
    cmd = [sys.executable, "-c", "import sys; sys.stdout.write('A' * (5 * 1024 * 1024))"]
    res = ResourceControllerV2.run_scoped_subprocess(
        cmd,
        memory_mb=128,
        timeout_s=15.0,
        require_hard_limit=False,
    )
    assert res.returncode == 0
    assert "truncated by amde_v75 ResourceControllerV2" in res.stdout
    assert len(res.stdout) < 4 * 1024 * 1024 + 256
