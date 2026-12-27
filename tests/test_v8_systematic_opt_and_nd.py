"""Regression and adversarial tests for AMDE V8 systematic optimization & N-D completion."""

from __future__ import annotations

import builtins
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from amde_v75.core import SecurityBoundaryError, ValidationError
from amde_v8.algorithm_ecosystem import _caruana_regression_weights
from amde_v8.discovery_engine import AdaptiveDiscoveryEngine
from amde_v8.distributed import (
    GENESIS_HASH,
    LocalCasObjectStore,
    LocalPartitionedWalLog,
    WorkerResultArtifact,
)
from amde_v8.modalities.audio import extract_audio_features
from amde_v8.modalities.cross_modal import evaluate_modality_dropout, fuse_multimodal_classify
from amde_v8.modalities.spatial_3d import extract_point_cloud_features, extract_voxel_features, regress_point_clouds
from amde_v8.modalities.spatiotemporal_4d import (
    analyze_spatiotemporal_4d,
    classify_spatiotemporal_4d,
    extract_4d_spatiotemporal_features,
    forecast_4d_energy_causal,
    regress_spatiotemporal_4d,
)
from amde_v8.nd_data import MODALITY_SPECS


def _make_worker_art(
    task_id: str,
    partition_id: str,
    seq: int,
    head: str,
    dig: str,
    *,
    status: str = "OK",
) -> WorkerResultArtifact:
    return WorkerResultArtifact(
        task_id=task_id,
        worker_id="w0",
        partition_id=partition_id,
        attempt=1,
        parent_head_seq=seq,
        parent_head_sha256=head,
        input_payload_sha256=dig,
        result_artifact_sha256=dig,
        status=status,
        metrics={},
        elapsed_ms=0.1,
        created_at="2026-12-27T00:00:00Z",
    )


def _synth_4d_volume(t_len: int, d: int, h: int, w: int, base: float, slope: float, *, hotspot: bool = False) -> list[list[list[list[float]]]]:
    out = []
    for t in range(t_len):
        vol = []
        for z in range(d):
            pl = []
            for y in range(h):
                row = []
                for x in range(w):
                    val = base + slope * t + 0.05 * z + 0.02 * y - 0.01 * x
                    if hotspot and z == d // 2 and y == h // 2 and x == w // 2:
                        val += 5.0
                    row.append(val)
                pl.append(row)
            vol.append(pl)
        out.append(vol)
    return out


def test_audio_rfft_matches_pure_python_fallback_and_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def _block_numpy(name: str, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("blocked for fallback parity check")
        return real_import(name, *args, **kwargs)

    for n in (128, 129, 10000, 16000, 16384, 16385):
        samples = [math.sin(2.0 * math.pi * 440.0 * i / 16000.0) + 0.3 * math.sin(2.0 * math.pi * 1200.0 * i / 16000.0) for i in range(n)]
        feat_fast = extract_audio_features(samples, 16000)

        monkeypatch.setattr(builtins, "__import__", _block_numpy)
        feat_py = extract_audio_features(samples, 16000)
        monkeypatch.setattr(builtins, "__import__", real_import)

        assert len(feat_fast) == len(feat_py)
        assert max(abs(a - b) for a, b in zip(feat_fast, feat_py, strict=True)) < 1e-12

    with pytest.raises(ValidationError):
        extract_audio_features([0.0] * 200 + [float("nan")] + [0.0] * 20, 16000)
    with pytest.raises(ValidationError):
        extract_audio_features([True] * 16, 16000)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        extract_audio_features(["0.1"] * 16, 16000)  # type: ignore[arg-type]
    # Phase 1: extreme-value finite audio (1e-320, 1e-200, 1e150, 1e200, 3e306, 1e307, 1e308) + parity
    for scale in (1e-320, 1e-200, 1e-100, 1e150, 1e200, 3e306, 1e307, 1e308):
        s_ext = [scale * math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(256)]
        f_ext = extract_audio_features(s_ext, 16000)
        assert all(math.isfinite(v) for v in f_ext)
        assert abs(math.sqrt(sum(v * v for v in f_ext)) - 1.0) < 1e-9
        monkeypatch.setattr(builtins, "__import__", _block_numpy)
        f_ext_py = extract_audio_features(s_ext, 16000)
        monkeypatch.setattr(builtins, "__import__", real_import)
        assert max(abs(a - b) for a, b in zip(f_ext, f_ext_py, strict=True)) < 1e-12
    # DC 1e-100 parity check (U-02: exact FFT vs naive-DFT floor rounding is ~1.8e-12 across scales including 1.0)
    s_dc = [1e-100] * 1024
    f_dc_fast = extract_audio_features(s_dc, 16000)
    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    f_dc_py = extract_audio_features(s_dc, 16000)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert max(abs(a - b) for a, b in zip(f_dc_fast, f_dc_py, strict=True)) < 1e-11

    proc = subprocess.run(
        [sys.executable, "-c", "import sys, amde_v8.modalities.audio; assert 'numpy' not in sys.modules"],
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_distributed_batch_commit_semantics_and_symlink_guard(tmp_path: Path) -> None:
    cas = LocalCasObjectStore(tmp_path / "cas")
    dig = cas.put_bytes(b'{"ok":true}')
    wal = LocalPartitionedWalLog(tmp_path / "wal")

    assert wal.commit_worker_results_batch([], object_store=cas) == []

    # Mixed batch: non-OK, OK (advances head), duplicate, stale parent
    arts = [
        _make_worker_art("bad", "p0", 0, GENESIS_HASH, dig, status="FAILED"),
        _make_worker_art("t1", "p0", 0, GENESIS_HASH, dig),
        _make_worker_art("t1", "p0", 0, GENESIS_HASH, dig),
        _make_worker_art("t2_stale", "p0", 0, GENESIS_HASH, dig),
    ]
    seen: set[str] = set()
    out = wal.commit_worker_results_batch(arts, object_store=cas, seen_task_ids=seen)
    assert [o["status"] for o in out] == ["REJECTED_NON_OK_RESULT", "COMMITTED", "DUPLICATE_IGNORED", "STALE_REJECTED"]
    assert seen == {"t1"}
    v = wal.verify_all()
    assert v["ok"] is True
    assert v["dedup_watermark"]["msg"] == "SYNCED"

    # allow_stale_parent=True commits both sequentially across partitions
    out2 = wal.commit_worker_results_batch(
        [
            _make_worker_art("t2", "p0", 0, GENESIS_HASH, dig),
            _make_worker_art("t3", "p1", 0, GENESIS_HASH, dig),
        ],
        object_store=cas,
        allow_stale_parent=True,
    )
    assert [o["status"] for o in out2] == ["COMMITTED", "COMMITTED"]
    v2 = wal.verify_all()
    assert v2["ok"] is True
    assert v2["dedup_watermark"]["msg"] == "SYNCED"
    assert v2["coordinator"]["count"] == 3

    # Missing / tampered CAS raises SecurityBoundaryError
    with pytest.raises(SecurityBoundaryError):
        wal.commit_worker_results_batch(
            [_make_worker_art("tampered", "p0", 0, GENESIS_HASH, "0" * 64)],
            object_store=cas,
        )

    # T-01: Invalid later partition_id fails upfront with zero partial commit to p0/coordinator
    coord_before = wal.verify_all()["coordinator"]["count"]
    with pytest.raises(ValidationError):
        wal.commit_worker_results_batch(
            [
                _make_worker_art("must_not_commit", "p0", 0, GENESIS_HASH, dig),
                _make_worker_art("bad_part", "../escape", 0, GENESIS_HASH, dig),
            ],
            object_store=cas,
            allow_stale_parent=True,
        )
    assert wal.verify_all()["coordinator"]["count"] == coord_before

    # T-05: >16 distinct partitions exercise bounded LRU eviction cleanly
    many_parts = [
        _make_worker_art(f"lru_{i}", f"part_{i:02d}", 0, GENESIS_HASH, dig)
        for i in range(20)
    ]
    out_lru = wal.commit_worker_results_batch(many_parts, object_store=cas, allow_stale_parent=True)
    assert all(o["status"] == "COMMITTED" for o in out_lru)
    v_lru = wal.verify_all()
    assert v_lru["ok"] is True
    assert v_lru["dedup_watermark"]["msg"] == "SYNCED"
    assert len(v_lru["partitions"]) >= 20

    # Phase 2.1: multi-thread concurrent batch commits + deleted dedup_db recovery + synchronous=FULL check
    import threading
    wal_cc = LocalPartitionedWalLog(tmp_path / "wal_cc")
    cas_cc = LocalCasObjectStore(tmp_path / "cas_cc")
    dig_cc = cas_cc.put_bytes(b'{"cc":1}')
    errs: list[Exception] = []

    def _worker(wid: int) -> None:
        try:
            batch = [_make_worker_art(f"cc_{wid}_{j}", f"p{wid % 3}", 0, GENESIS_HASH, dig_cc) for j in range(15)]
            out_cc = wal_cc.commit_worker_results_batch(batch, object_store=cas_cc, allow_stale_parent=True)
            assert all(o["status"] == "COMMITTED" for o in out_cc)
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(w,)) for w in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errs, errs
    assert wal_cc.verify_all()["coordinator"]["count"] == 60
    assert wal_cc.verify_all()["dedup_watermark"]["msg"] == "SYNCED"

    # U-12: verify PRAGMA synchronous==2 (FULL) on coordinator and dedup DBs + restart recovery after dedup_db loss
    import sqlite3
    from contextlib import closing
    for dbp in (wal_cc.coordinator_db, wal_cc.dedup_db):
        with closing(sqlite3.connect(str(dbp))) as _c:
            assert _c.execute("PRAGMA synchronous").fetchone()[0] == 2
    wal_cc.dedup_db.unlink()
    wal_restarted = LocalPartitionedWalLog(tmp_path / "wal_cc")
    dup_out = wal_restarted.commit_worker_results_batch(
        [_make_worker_art("cc_0_0", "p0", 0, GENESIS_HASH, dig_cc)],
        object_store=cas_cc,
        allow_stale_parent=True,
    )
    assert dup_out[0]["status"] == "DUPLICATE_IGNORED"
    v_rec = wal_restarted.verify_all()
    assert v_rec["ok"] is True and v_rec["dedup_watermark"]["msg"] == "SYNCED"

    # Symlink sidecar guard via _reject_symlinks_str
    sym_target = tmp_path / "target"
    sym_target.write_text("x", encoding="utf-8")
    sym_path = tmp_path / "fake.sqlite3-wal"
    try:
        sym_path.symlink_to(sym_target)
    except OSError:
        pytest.skip("Symlink creation unsupported on this platform")
    with pytest.raises(SecurityBoundaryError):
        wal._reject_symlinks_str((str(sym_path),))


def test_spatiotemporal_4d_features_supervised_and_causal(tmp_path: Path) -> None:
    assert MODALITY_SPECS["spatiotemporal_4d"]["model_pipeline_status"] == "CPU_SUPERVISED_AND_STREAMING_NEURAL_OPTIONAL"

    v_iso = _synth_4d_volume(6, 3, 3, 3, 1.0, 0.2, hotspot=True)
    f_iso = extract_4d_spatiotemporal_features(v_iso, spacing=(1.0, 1.0, 1.0))
    f_aniso = extract_4d_spatiotemporal_features(v_iso, spacing=(4.0, 1.0, 0.5))
    assert len(f_iso) == 24
    assert f_iso != f_aniso

    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(v_iso, spacing=(1.0, 0.0, 1.0))
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(v_iso, spacing=(True, 1.0, 1.0))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(v_iso, threshold=True)  # type: ignore[arg-type]
    bad_nan = _synth_4d_volume(3, 2, 2, 2, 1.0, 0.1)
    bad_nan[1][0][0][0] = float("nan")
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(bad_nan)
    with pytest.raises(ValidationError):
        extract_voxel_features(bad_nan[1])
    bad_shape = _synth_4d_volume(3, 2, 2, 2, 1.0, 0.1)
    bad_shape[2] = bad_shape[2][:1]
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(bad_shape)

    # Classification (centroid, logreg, receipt with isolated_replay=False, empty test set)
    tr_v = [_synth_4d_volume(6, 3, 3, 3, 1.0 + 0.05 * i, 0.5) for i in range(6)] + [
        _synth_4d_volume(6, 3, 3, 3, 4.0 + 0.05 * i, -0.5, hotspot=True) for i in range(6)
    ]
    tr_y = [0] * 6 + [1] * 6
    te_v = [_synth_4d_volume(6, 3, 3, 3, 1.1, 0.45), _synth_4d_volume(6, 3, 3, 3, 4.2, -0.45, hotspot=True)]
    te_y = [0, 1]

    r_cent = classify_spatiotemporal_4d(tr_v, tr_y, te_v, test_labels=te_y, model="centroid")
    assert r_cent.metrics["accuracy"] == 1.0
    assert r_cent.metrics["isolated_replay"] is False

    r_lr = classify_spatiotemporal_4d(tr_v, tr_y, te_v, test_labels=te_y, model="logreg", workspace_dir=tmp_path / "ws4d")
    assert r_lr.metrics["accuracy"] == 1.0
    assert r_lr.metrics["isolated_replay"] is False
    # T-02: honest boundary — in-process replay does NOT set verified_independently=True
    assert r_lr.verified_independently is False
    assert r_lr.metrics["in_process_replay_verified"] is True
    assert r_lr.metrics["verification_verdict"] == "VERIFIED"
    specs = list((tmp_path / "ws4d").glob("st4d_spec_*.json"))
    rcpts = list((tmp_path / "ws4d").glob("st4d_receipt_*.json"))
    assert len(specs) == 1 and len(rcpts) == 1
    from amde_v8.replay_contract import VerificationReceipt
    import json
    rcpt_obj = VerificationReceipt.from_dict(json.loads(rcpts[0].read_text(encoding="utf-8")))
    assert rcpt_obj.verify_integrity(require_isolated=True) == (False, "isolated_replay_required")
    assert rcpt_obj.verify_integrity(require_isolated=False) == (True, "ok")

    # T-11: empty test preserves chosen logreg algo and bool seed rejected upfront
    r_empty = classify_spatiotemporal_4d(tr_v, tr_y, [], test_labels=[], model="logreg")
    assert r_empty.provider_id == "amde.v8.spatiotemporal_4d_logreg"
    assert r_empty.metrics["metric_status"] == "NO_TEST_SAMPLES"
    with pytest.raises(ValidationError):
        classify_spatiotemporal_4d(tr_v, tr_y, te_v, seed=True)  # type: ignore[arg-type]

    # T-07: constant 1x1x1, 2x2x2, 3x3x3 volumes yield zero radial contrast (index 13)
    for sz in (1, 2, 3):
        cvol = [[[[2.0 for _ in range(sz)] for _ in range(sz)] for _ in range(sz)] for _ in range(2)]
        assert extract_4d_spatiotemporal_features(cvol)[13] == 0.0

    # T-09: numpy scalar spacing allowed; bool voxel rejected
    assert len(extract_4d_spatiotemporal_features(v_iso, spacing=(np.int64(1), np.float32(2.0), 1))) == 24
    bool_vol = [[[[True, False], [False, True]], [[False, True], [True, False]]]] * 2
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(bool_vol)  # type: ignore[arg-type]

    # T-03: ill-conditioned l2=0 regression (n=10 < p=24) must not explode via Z.T @ Z
    tr_ill_y = [1.0 + 2.0 * i for i in range(10)]
    tr_ill_v = [_synth_4d_volume(5, 2, 2, 2, y, 0.3 + 1e-3 * i) for i, y in enumerate(tr_ill_y)]

    # Regression (beats mean baseline + exact MAE check)
    tr_reg_y = [1.0 + 2.0 * i for i in range(10)]
    tr_reg_v = [_synth_4d_volume(5, 2, 2, 2, y, 0.3) for y in tr_reg_y]
    te_reg_y = [3.5, 11.5, 16.5]
    te_reg_v = [_synth_4d_volume(5, 2, 2, 2, y, 0.3) for y in te_reg_y]
    r_reg = regress_spatiotemporal_4d(tr_reg_v, tr_reg_y, te_reg_v, test_targets=te_reg_y, l2=0.0)
    assert r_reg.metrics["rmse"] < r_reg.metrics["baseline_mean_rmse"]
    expected_mae = sum(abs(p - y) for p, y in zip(r_reg.predictions, te_reg_y, strict=True)) / len(te_reg_y)
    assert abs(r_reg.metrics["mae"] - round(expected_mae, 6)) <= 1e-6
    r_ill2 = regress_spatiotemporal_4d(tr_ill_v, tr_ill_y, te_reg_v, test_targets=te_reg_y, l2=0.0)
    assert all(math.isfinite(p) for p in r_ill2.predictions)
    assert r_ill2.metrics["rmse"] < 10.0  # was 1929.50 before SVD lstsq fix!
    with pytest.raises(ValidationError):
        regress_spatiotemporal_4d(tr_reg_v, tr_reg_y, te_reg_v, l2=True)  # type: ignore[arg-type]

    # T-08: overflow-safe 1e200 forecast energy
    big_vol = [[[[1e200, 1e200], [1e200, 1e200]], [[1e200, 1e200], [1e200, 1e200]]] for _ in range(5)]
    r_big = forecast_4d_energy_causal(big_vol, horizon=1, min_train=3)
    assert all(math.isfinite(p) for p in r_big.predictions)
    assert math.isfinite(r_big.metrics["rmse_damped_trend"])

    # Phase 1.1: extreme-value 4D feature extraction, analyze_spatiotemporal_4d, l2_normalize, cosine_sim
    from amde_v8.modalities import cosine_sim, l2_normalize
    for sc in (1e-200, 1e100, 1e150, 1e200):
        ve = [[[[sc * (1.0 + 0.1 * t), sc * 0.8], [sc * 0.5, sc * 1.2]], [[sc * 0.9, sc * 1.1], [sc * 0.7, sc * 1.3]]] for t in range(4)]
        fe = extract_4d_spatiotemporal_features(ve)
        assert len(fe) == 24 and all(math.isfinite(x) for x in fe)
        assert abs(math.sqrt(sum(x * x for x in fe)) - 1.0) < 1e-9
        assert extract_4d_spatiotemporal_features(ve) == fe  # deterministic
        assert all(math.isfinite(x) for x in l2_normalize([sc, -sc, 0.5 * sc]))
        assert abs(cosine_sim([sc, 2.0 * sc], [sc, 2.0 * sc]) - 1.0) < 1e-12
    # Near-float64-max constant volume succeeds; extreme opposite-signed difference raises ValidationError
    v_max = [[[[1e307, 1e307], [1e307, 1e307]]] for _ in range(3)]
    fe_max = extract_4d_spatiotemporal_features(v_max)
    assert len(fe_max) == 24 and all(math.isfinite(x) for x in fe_max)
    v_opp = [[[[1e308, -1e308], [0.0, 0.0]]] for _ in range(3)]
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(v_opp)
    v_opp_t = [[[[1e308]]], [[[-1e308]]], [[[0.0]]]]
    with pytest.raises(ValidationError):
        analyze_spatiotemporal_4d(v_opp_t)
    # Mixed extreme magnitude + analyze_spatiotemporal_4d 1e200 succeeds cleanly
    an_big = analyze_spatiotemporal_4d(big_vol)
    assert math.isfinite(an_big.metrics["mean_flux"]) and math.isfinite(an_big.metrics["max_flux"])
    # Scale-covariant indices (excluding dimensionless pk_f=9, occ_m=14, occ_delta=15) preserve direction across 1.0 vs 1e150
    v_1 = [[[[1.0 + 0.1 * t, 0.5], [0.2, 1.3]]] for t in range(4)]
    v_150 = [[[[1e150 * (1.0 + 0.1 * t), 1e150 * 0.5], [1e150 * 0.2, 1e150 * 1.3]]] for t in range(4)]
    f_1 = extract_4d_spatiotemporal_features(v_1, threshold=0.0)
    f_150 = extract_4d_spatiotemporal_features(v_150, threshold=0.0)
    cov_idx = [i for i in range(24) if i not in (9, 14, 15)]
    assert abs(cosine_sim([f_1[i] for i in cov_idx], [f_150[i] for i in cov_idx]) - 1.0) < 1e-12
    # StreamingMeanVariance strict type & overflow checks
    from amde_v8.nd_data import StreamingMeanVariance
    smv = StreamingMeanVariance()
    with pytest.raises(ValidationError):
        smv.update_chunk(0, [True, 1.0])  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        smv.update_chunk(0, [1e200, -1e200])
    smv.update_chunk(0, [float("nan"), 2.0, 4.0], reject_nonfinite=False)
    assert smv.count == 2 and abs(smv.mean - 3.0) < 1e-12
    with pytest.raises(ValidationError):
        smv.update_chunk(3, [np.bool_(True)], reject_nonfinite=False)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        smv.update_chunk(3, [np.array([1.0, 2.0])], reject_nonfinite=False)  # type: ignore[arg-type]
    # U-03: dimensionless radial_contrast / mu_i ratio invariant across 1e-300..1e308 spacing (zero clamp/overflow)
    v4 = [[[[float(z == 1 or z == 2) for x in range(4)] for y in range(4)] for z in range(4)] for _ in range(2)]
    f_sp1 = extract_4d_spatiotemporal_features(v4, spacing=(1.0, 1.0, 1.0))
    f_tiny = extract_4d_spatiotemporal_features(v4, spacing=(1e-300, 1e-300, 1e-300))
    f_huge = extract_4d_spatiotemporal_features(v4, spacing=(1e308, 1e308, 1e308))
    ratio_1 = f_sp1[13] / f_sp1[0]
    assert f_tiny[13] > 0.0 and abs((f_tiny[13] / f_tiny[0]) - ratio_1) < 1e-12
    assert f_huge[13] > 0.0 and abs((f_huge[13] / f_huge[0]) - ratio_1) < 1e-12
    # U-04: negative checkpoint state & bool volume with next_t==T rejected; 1e-15 anomaly detected
    ck_neg = tmp_path / "ck_neg.json"
    v_ok2 = [[[[1.0]]], [[[2.0]]]]
    analyze_spatiotemporal_4d(v_ok2, checkpoint_path=ck_neg)
    ck_obj = json.loads(ck_neg.read_text(encoding="utf-8"))
    ck_obj["flux_curve"] = [-999.0]
    ck_neg.write_text(json.dumps(ck_obj), encoding="utf-8")
    with pytest.raises(ValidationError):
        analyze_spatiotemporal_4d(v_ok2, checkpoint_path=ck_neg)
    v_anom_15 = [[[[0.0]]], [[[1e-15]]], [[[2e-15]]], [[[3e-15]]], [[[1e-13]]]]
    assert analyze_spatiotemporal_4d(v_anom_15).metrics["anomaly_timesteps"] == [4]
    # U-09: constant 1e308 causal forecast stays finite
    v_308 = [[[[1e308]]] for _ in range(5)]
    r_308 = forecast_4d_energy_causal(v_308, horizon=1, min_train=3)
    assert all(math.isfinite(p) for p in r_308.predictions)
    # U-07: ndarray rejected as ValidationError (never ValueError)
    with pytest.raises(ValidationError):
        l2_normalize([np.array([1.0, 2.0])])  # type: ignore[list-item]
    # Verify non-finite & inf rejection in 4D
    bad_inf = _synth_4d_volume(3, 2, 2, 2, 1.0, 0.1)
    bad_inf[0][0][0][0] = float("-inf")
    with pytest.raises(ValidationError):
        extract_4d_spatiotemporal_features(bad_inf)

    # Causal forecast beats naive on linear ramp AND obeys strict no-future-lookahead
    ramp = _synth_4d_volume(10, 2, 2, 2, 1.0, 1.0)
    r_fc = forecast_4d_energy_causal(ramp, horizon=1, min_train=3)
    assert r_fc.metrics["rmse_damped_trend"] < r_fc.metrics["rmse_naive_persistence"]
    ramp_poison = _synth_4d_volume(10, 2, 2, 2, 1.0, 1.0)
    ramp_poison[-1] = [[[999.0, 999.0], [999.0, 999.0]], [[999.0, 999.0], [999.0, 999.0]]]
    r_fc_p = forecast_4d_energy_causal(ramp_poison, horizon=1, min_train=3)
    # Predictions strictly before the poisoned final timestep must remain identical
    assert r_fc.predictions[:-1] == r_fc_p.predictions[:-1]

    # Checkpoint safety: dir rejected; POSIX FIFO rejected
    ck_dir = tmp_path / "ck_is_dir"
    ck_dir.mkdir()
    with pytest.raises(ValidationError):
        analyze_spatiotemporal_4d(ramp[:3], checkpoint_path=ck_dir)
    if os.name != "nt" and hasattr(os, "mkfifo"):
        fifo = tmp_path / "ck.fifo"
        os.mkfifo(fifo)
        with pytest.raises(ValidationError):
            analyze_spatiotemporal_4d(ramp[:3], checkpoint_path=fifo)


def test_spatial_3d_anisotropy_and_regression() -> None:
    pts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    f_iso = extract_point_cloud_features(pts, spacing=(1.0, 1.0, 1.0))
    f_aniso = extract_point_cloud_features(pts, spacing=(1.0, 1.0, 5.0))
    assert f_iso != f_aniso

    tr_c = [[(0.0, 0.0, 0.0), (s, 0.0, 0.0), (0.0, s, 0.0), (0.0, 0.0, s)] for s in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]
    tr_y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    te_c = [[(0.0, 0.0, 0.0), (s, 0.0, 0.0), (0.0, s, 0.0), (0.0, 0.0, s)] for s in (2.5, 4.5)]
    te_y = [2.5, 4.5]
    res = regress_point_clouds(tr_c, tr_y, te_c, test_targets=te_y, l2=0.1)
    assert res.metrics["rmse"] < res.metrics["baseline_mean_rmse"]
    with pytest.raises(ValidationError):
        regress_point_clouds(tr_c, tr_y, te_c, l2=-1.0)
    with pytest.raises(ValidationError):
        regress_point_clouds(tr_c, tr_y, te_c, l2="0.1")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        extract_point_cloud_features(pts, spacing=("1.0", "2.0", "3.0"))  # type: ignore[arg-type]
    # Phase 1.3: extreme-value 3D point cloud & voxel safety
    pts_big = [(1e200 * x, 1e200 * y, 1e200 * z) for x, y, z in pts]
    fb = extract_point_cloud_features(pts_big)
    assert all(math.isfinite(v) for v in fb)
    with pytest.raises(ValidationError):
        extract_voxel_features([[[1.0]]], threshold=True)  # type: ignore[arg-type]
    assert all(math.isfinite(v) for v in extract_voxel_features([[[1e307, 1e307]]]))
    # U-01: detect_point_cloud_outliers raises ValidationError instead of returning NaN on 1.5e308 hypot overflow
    from amde_v8.modalities.spatial_3d import detect_point_cloud_outliers
    with pytest.raises(ValidationError):
        detect_point_cloud_outliers([(1.5e308, 1.5e308, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    # U-05: 1e-200 aspect ratio preserved & 100-cluster + 1.5e308 outlier stays finite
    from amde_v8.modalities import cosine_sim
    f_tiny = extract_point_cloud_features([(0.0, 0.0, 0.0), (1e-200, 0.0, 0.0), (0.0, 1e-200, 0.0), (0.0, 0.0, 1e-200)])
    f_unit = extract_point_cloud_features([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
    assert abs(cosine_sim(f_tiny[:6], f_unit[:6]) - 1.0) < 1e-12
    assert f_tiny[3] > 0.4 and f_tiny[4] > 0.4  # non-collapsed aspect ratios
    pts_out = [(0.0, 0.0, 0.0)] * 100 + [(1.5e308, 1.5e308, 0.0)]
    assert all(math.isfinite(v) for v in extract_point_cloud_features(pts_out))


def test_cross_modal_nan_guard_and_dropout() -> None:
    tr = {"m1": [[1.0, 0.0], [1.1, 0.1], [0.0, 1.0], [0.1, 1.1]], "m2": [[2.0, 0.0], [2.1, 0.0], [0.0, 2.0], [0.0, 2.1]]}
    ty = [0, 0, 1, 1]
    te = {"m1": [[1.0, 0.05], [0.05, 1.0]], "m2": [[2.0, 0.1], [0.1, 2.0]]}
    ev = evaluate_modality_dropout(tr, ty, te, [0, 1])
    assert ev["scores_calibrated"] is False
    assert ev["full_accuracy"] == 1.0
    assert set(ev["single_modality_dropped"].keys()) == {"m1", "m2"}
    assert ev["single_modality_dropped"]["m1"]["all_missing_fallback_count"] == 0

    # T-13: all-missing fallback count surfaced & empty test marked NO_TEST_SAMPLES
    te_all_miss = {"m1": [[1.0, 0.05], [0.05, 1.0]], "m2": [None, None]}
    ev_am = evaluate_modality_dropout(tr, ty, te_all_miss, [0, 1], weights={"m1": 1.0, "m2": 1.0})
    assert ev_am["single_modality_dropped"]["m1"]["all_missing_fallback_count"] == 2
    ev_empty = evaluate_modality_dropout(tr, ty, {"m1": [], "m2": []}, [])
    assert ev_empty["metric_status"] == "NO_TEST_SAMPLES"

    bad_te = {"m1": [[float("nan"), 0.0], [0.0, 1.0]], "m2": te["m2"]}
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr, ty, bad_te, [0, 1])

    # Phase 1.2: strict cross-modal type rejection (bool, np.bool_, str, bytes, complex, inf) in train/test/weights
    for bad_val in (True, np.bool_(False), "1.0", b"1.0", complex(1.0, 0.0), float("inf"), float("-inf")):
        bad_tr = {"m1": [[bad_val, 0.0], [1.1, 0.1], [0.0, 1.0], [0.1, 1.1]], "m2": tr["m2"]}
        with pytest.raises(ValidationError):
            fuse_multimodal_classify(bad_tr, ty, te, [0, 1])
        bad_t = {"m1": [[bad_val, 0.0], [0.0, 1.0]], "m2": te["m2"]}
        with pytest.raises(ValidationError):
            fuse_multimodal_classify(tr, ty, bad_t, [0, 1])
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr, ty, te, [0, 1], weights={"m1": True, "m2": 1.0})  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr, ty, te, [0, 1], weights={"m1": "1.0", "m2": 1.0})  # type: ignore[arg-type]
    # U-06 & U-10: 1e308 weights do not overflow w_sum; unknown weight keys rejected
    r_wbig = fuse_multimodal_classify(tr, ty, te, [0, 1], weights={"m1": 1e308, "m2": 1e308})
    assert r_wbig.metrics["accuracy"] == 1.0
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr, ty, te, [0, 1], weights={"m1": 1.0, "m2": 1.0, "unknown": 1.0})


def test_caruana_vectorized_parity_and_simplex_asymmetric_blend(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    n = 600
    y = rng.normal(0.0, 1.0, n)
    oof = {
        "m0": (y + rng.normal(0.0, 0.30, n)).tolist(),
        "m1": (y + rng.normal(0.0, 0.35, n)).tolist(),
        "m2": (y + rng.normal(0.0, 0.60, n)).tolist(),
    }
    w_vec = _caruana_regression_weights(oof, y.tolist(), max_steps=20, mode="greedy", early_stop=True)

    real_import = builtins.__import__

    def _block_numpy(name: str, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("blocked for fallback parity check")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    w_py = _caruana_regression_weights(oof, y.tolist(), max_steps=20, mode="greedy", early_stop=True)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert max(abs(w_vec[k] - w_py[k]) for k in w_vec) < 1e-12

    # Asymmetric optimal blend 0.8*a + 0.2*b = y exactly
    base = np.linspace(-2.0, 2.0, 100)
    err = np.sin(np.linspace(0.0, 12.0, 100))
    oof_asym = {"a": (base + 0.2 * err).tolist(), "b": (base - 0.8 * err).tolist()}
    w_early = _caruana_regression_weights(oof_asym, base.tolist(), max_steps=20, mode="greedy", early_stop=True)
    w_sim = _caruana_regression_weights(oof_asym, base.tolist(), max_steps=20, mode="simplex")
    assert w_early["a"] == 1.0 and w_early["b"] == 0.0  # legacy early-stop stops at step 2
    assert abs(w_sim["a"] - 0.8) < 1e-3 and abs(w_sim["b"] - 0.2) < 1e-3
    assert abs(sum(w_sim.values()) - 1.0) < 1e-5

    # T-04: collinear ill-conditioned OOF + 1e200 finite scale safety + k=1
    t_grid = np.linspace(0.0, 10.0, 200)
    err_c = np.sin(t_grid)
    oof_col = {"a": (t_grid + 0.001 * err_c).tolist(), "b": (t_grid - 0.009 * err_c).tolist()}
    w_col = _caruana_regression_weights(oof_col, t_grid.tolist(), mode="simplex")
    assert abs(w_col["a"] - 0.9) < 0.02 and abs(w_col["b"] - 0.1) < 0.02
    w_big = _caruana_regression_weights({"a": [1e200, 1e200], "b": [1e200 * 0.5, 1e200 * 0.5]}, [1e200, 1e200], mode="simplex")
    assert abs(w_big["a"] - 1.0) < 1e-6
    assert _caruana_regression_weights({"only": [1.0, 2.0]}, [1.0, 2.0], mode="simplex") == {"only": 1.0}

    # T-06: pure-Python NaN parity & bool rejection on both paths
    with pytest.raises(ValidationError):
        _caruana_regression_weights({"a": [True, False]}, [0.0, 1.0])
    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    try:
        with pytest.raises(ValidationError):
            _caruana_regression_weights({"a": [float("nan"), 1.0], "b": [1.0, 2.0]}, [1.0, 2.0])
    finally:
        monkeypatch.setattr(builtins, "__import__", real_import)


def test_discovery_engine_reports_cooperative_timeout_enforcement(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    eng = AdaptiveDiscoveryEngine(tmp_path / "ws_disc")
    rep = eng.discover_tabular(
        X[:60], y[:60],
        X_test=X[60:], y_test=y[60:],
        task="classification",
        run_id="coop_timeout_check",
        time_budget_s=15.0,
        seed=42,
    )
    assert rep.resource_report["timeout_enforcement"] == "COOPERATIVE_BOUNDARY_CHECKS"

    from amde_v8.nd_data import NDTensorContract
    mm_rep = eng.discover_multimodal(
        {"m1": [[1.0, 0.0], [1.1, 0.1], [0.0, 1.0], [0.1, 1.1]], "m2": [[2.0, 0.0], [2.1, 0.0], [0.0, 2.0], [0.0, 2.1]]},
        [0, 0, 1, 1],
        {"m1": [[1.0, 0.05], [0.05, 1.0]], "m2": [[2.0, 0.1], [0.1, 2.0]]},
        [0, 1],
        nd_contracts=(NDTensorContract(modality="tabular", shape=(4, 2), axis_roles=("N", "F"), dtype="float64", metadata={"feature_names": ["f0", "f1"]}),),
        run_id="coop_timeout_mm",
    )
    assert mm_rep.resource_report["timeout_enforcement"] == "COOPERATIVE_BOUNDARY_CHECKS"
