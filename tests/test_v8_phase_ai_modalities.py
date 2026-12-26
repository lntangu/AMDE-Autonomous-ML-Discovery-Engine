"""Phase AI tests: Real end-to-end tests across all 9 modalities + cross-modal fusion."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import wave

from amde_v8.modalities.audio import classify_audio, read_wav_mono
from amde_v8.modalities.cross_modal import cross_modal_retrieval, fuse_multimodal_classify
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.image_2d import classify_images, detect_image_anomalies
from amde_v8.modalities.spatial_3d import classify_point_clouds, detect_point_cloud_outliers, extract_voxel_features
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.modalities.text import classify_text, detect_text_anomalies, retrieve_documents
from amde_v8.modalities.timeseries import detect_change_points, evaluate_temporal_cv
from amde_v8.modalities.video import classify_videos, detect_video_events


def test_text_modality_end_to_end() -> None:
    tr_docs = [
        "gradient descent optimizer learning rate convergence",
        "stochastic momentum neural network loss minimization",
        "sql database wal ledger sqlite transaction durability",
        "hash chain audit provenance event store backup",
    ]
    tr_y = ["ml", "ml", "sys", "sys"]
    te_docs = ["adam optimizer momentum loss", "sqlite wal hash provenance"]
    res = classify_text(tr_docs, tr_y, te_docs, ["ml", "sys"])
    assert res.metrics["accuracy"] == 1.0
    hits = retrieve_documents("sqlite hash audit", tr_docs, top_k=2)
    assert hits[0]["index"] in (2, 3)
    anom = detect_text_anomalies(tr_docs[:2], ["gradient momentum loss", "banana pineapple mango"])
    assert anom.predictions[1] > anom.predictions[0]


def test_image_and_video_modalities_end_to_end() -> None:
    def make_img(val_left: float, val_right: float):
        return [[[val_left if x < 4 else val_right] for x in range(8)] for _ in range(8)]

    dark_imgs = [make_img(10.0, 20.0), make_img(15.0, 25.0)]
    bright_imgs = [make_img(220.0, 240.0), make_img(210.0, 235.0)]
    res = classify_images(dark_imgs + bright_imgs, ["d", "d", "b", "b"], [make_img(12.0, 22.0), make_img(230.0, 238.0)], ["d", "b"])
    assert res.metrics["accuracy"] == 1.0
    an = detect_image_anomalies(dark_imgs, [make_img(12.0, 22.0), make_img(250.0, 250.0)])
    assert an.predictions[1] > an.predictions[0]

    # Video: brightening sequence vs darkening sequence + motion burst
    v_up = [make_img(10 + 40 * t, 10 + 40 * t) for t in range(5)]
    v_dn = [make_img(220 - 40 * t, 220 - 40 * t) for t in range(5)]
    vres = classify_videos([v_up, v_dn], ["up", "dn"], [v_up, v_dn], fps=10.0, test_labels=["up", "dn"])
    assert vres.metrics["accuracy"] == 1.0
    v_burst = [make_img(20, 20), make_img(20, 20), make_img(240, 240), make_img(240, 240), make_img(240, 240)]
    ev = detect_video_events(v_burst, fps=10.0, z_threshold=1.0)
    assert 2 in ev.predictions


def test_audio_modality_wav_and_classification(tmp_path: Path) -> None:
    sr = 1000
    def sine(freq: float) -> list[float]:
        return [math.sin(2.0 * math.pi * freq * t / sr) for t in range(128)]

    wav_path = tmp_path / "tone.wav"
    sig = sine(100.0)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(sig)}h", *[int(x * 16000) for x in sig]))
    loaded, got_sr = read_wav_mono(wav_path)
    assert got_sr == sr and len(loaded) == len(sig)

    res = classify_audio([sine(60.0), sine(65.0), sine(350.0), sine(380.0)], ["low", "low", "high", "high"], [sine(62.0), sine(360.0)], sample_rate_hz=sr, test_labels=["low", "high"])
    assert res.metrics["accuracy"] == 1.0


def test_timeseries_temporal_cv_and_changepoint() -> None:
    series = [10.0 + 0.5 * t + (2.0 if t % 7 == 0 else 0.0) for t in range(48)]
    res = evaluate_temporal_cv(series, horizon=4, min_train=16, season=7)
    assert set(res.metrics["models"].keys()) == {"naive", "seasonal_naive", "moving_average", "holt_linear", "lag_ridge"}
    assert res.metrics["models"]["holt_linear"]["rmse"] < res.metrics["models"]["naive"]["rmse"]

    shifted = [1.0] * 20 + [10.0] * 20
    cps = detect_change_points(shifted, threshold_sigma=2.0)
    assert any(18 <= c <= 26 for c in cps)


def test_graph_3d_4d_and_cross_modal_end_to_end(tmp_path: Path) -> None:
    # Two-community graph + bridge
    edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)]
    g = SimpleGraph(6, edges)
    assert len(g.connected_components()) == 1
    assert len(g.detect_communities_label_prop()) == 6
    nc = g.node_classification_label_prop({0: "A", 4: "B"}, [1, 2, 3, 5], ["A", "A", "A", "B"])
    assert nc.metrics["accuracy"] >= 0.75
    links = g.predict_links_adamic_adar([(0, 4), (1, 5)])
    assert len(links) == 2
    an = g.structural_anomaly_scores()
    assert len(an.predictions) == 6

    line_pc = [(float(i), 0.0, 0.0) for i in range(10)]
    cube_pc = [(float(x), float(y), float(z)) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    r3 = classify_point_clouds([line_pc, cube_pc], ["line", "cube"], [line_pc, cube_pc], ["line", "cube"])
    assert r3.metrics["accuracy"] == 1.0
    out3 = detect_point_cloud_outliers(cube_pc + [(20.0, 20.0, 20.0)], k=3)
    assert out3.predictions[-1] > out3.predictions[0]
    assert len(extract_voxel_features([[[1.0, 0.0], [0.0, 1.0]]])) >= 4

    vol_calm = [[[1.0, 1.0], [1.0, 1.0]]]
    vol_jump = [[[9.0, 9.0], [9.0, 9.0]]]
    ck = tmp_path / "st4d.json"
    r4 = analyze_spatiotemporal_4d([vol_calm, vol_calm, vol_calm, vol_jump, vol_jump, vol_jump], checkpoint_path=ck)
    assert 3 in r4.predictions
    assert ck.is_file()

    # Cross-modal fusion + missing modality fallback
    tr_m = {
        "m1": [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
        "m2": [[1.0, 0.0], [0.95, 0.05], [0.0, 1.0], [0.05, 0.95]],
    }
    te_m = {
        "m1": [[0.92, 0.08], None, [0.05, 0.95]],
        "m2": [[0.88, 0.12], [0.95, 0.05], None],
    }
    for mode in ("early", "late", "hybrid"):
        cm = fuse_multimodal_classify(tr_m, [0, 0, 1, 1], te_m, [0, 0, 1], fusion=mode)
        assert cm.metrics["accuracy"] == 1.0
        assert cm.metrics["missing_modality_samples_handled"] == 2
        assert cm.metrics["scores_calibrated"] is False
    ret = cross_modal_retrieval([[1.0, 0.0], [0.0, 1.0]], [[0.99, 0.01], [0.01, 0.99]], top_k=1)
    assert ret["recall_at_k"] == 1.0 and ret["mrr"] == 1.0
