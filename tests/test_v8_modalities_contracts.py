"""End-to-end contract & boundary tests for all 9 CPU-first modalities + lazy neural providers."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import sys
import wave

import pytest

from amde_v75.core import ValidationError
from amde_v8.modalities.audio import classify_audio, read_wav_mono
from amde_v8.modalities.cross_modal import cross_modal_retrieval, fuse_multimodal_classify
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.image_2d import classify_images
from amde_v8.modalities.spatial_3d import classify_point_clouds, extract_voxel_features
from amde_v8.modalities.spatiotemporal_4d import analyze_spatiotemporal_4d
from amde_v8.modalities.text import classify_text, retrieve_documents
from amde_v8.modalities.video import classify_videos, detect_video_events


def test_modalities_lazy_imports_no_heavy_deps() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import amde_v8.modalities.text, amde_v8.modalities.image_2d, "
            "amde_v8.modalities.audio, amde_v8.modalities.video, amde_v8.modalities.graph, "
            "amde_v8.modalities.spatial_3d, amde_v8.modalities.spatiotemporal_4d, "
            "amde_v8.modalities.cross_modal, amde_v8.modalities.neural_providers, "
            "amde_v8.modalities.optional_providers; "
            "print(any(m in sys.modules for m in ('torch','torchvision','transformers','PIL','numpy','sklearn')))",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert proc.stdout.strip() == "False"


def test_all_cpu_modalities_end_to_end_and_contract_errors(tmp_path: Path) -> None:
    # Text
    t_res = classify_text(
        ["matrix eigenvalue solver", "linear algebra hessian", "conformal prediction interval", "forecast quantile horizon"],
        ["opt", "opt", "ts", "ts"],
        ["eigenvalue algebra", "quantile forecast"],
        ["opt", "ts"],
    )
    assert t_res.metrics["accuracy"] == 1.0
    assert retrieve_documents("conformal forecast", ["matrix solver", "conformal interval forecast"], top_k=1)[0]["index"] == 1

    # Image 2D
    bright = [[[220.0, 220.0, 220.0] for _ in range(4)] for _ in range(4)]
    dark = [[[15.0, 15.0, 15.0] for _ in range(4)] for _ in range(4)]
    im_res = classify_images([bright, dark], ["b", "d"], [bright, dark], ["b", "d"])
    assert im_res.metrics["accuracy"] == 1.0

    # Audio WAV read + spectral classify
    wav_path = tmp_path / "tone.wav"
    sr = 1000
    pcm = [int(16000 * math.sin(2.0 * math.pi * 60.0 * i / sr)) for i in range(64)]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
    samples, out_sr = read_wav_mono(wav_path)
    assert out_sr == sr and len(samples) == 64
    low_t = [math.sin(2.0 * math.pi * 40.0 * i / sr) for i in range(64)]
    hi_t = [math.sin(2.0 * math.pi * 320.0 * i / sr) for i in range(64)]
    au_res = classify_audio([low_t, hi_t], ["lo", "hi"], [low_t, hi_t], sample_rate_hz=sr, test_labels=["lo", "hi"])
    assert au_res.metrics["accuracy"] == 1.0

    # Video temporal burst & classification (single transition diff=[0,0,0,205,0] -> z=2.0 > 1.5)
    static_v = [dark, dark, dark, dark, dark, dark]
    burst_v = [dark, dark, dark, dark, bright, bright]
    assert detect_video_events(burst_v, fps=10.0, z_threshold=1.5).metrics["event_count"] == 1
    assert classify_videos([static_v, burst_v], ["s", "b"], [static_v, burst_v], fps=10.0, test_labels=["s", "b"]).metrics["accuracy"] == 1.0

    # Graph bounds & link prediction
    g = SimpleGraph(5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)])
    assert len(g.connected_components()) == 1
    assert g.predict_links_adamic_adar([(0, 3)])[0]["common_neighbors"] == 1
    with pytest.raises(ValidationError):
        g.predict_links_adamic_adar([(0, 9)])

    # 3D point cloud + voxel validation
    line_pc = [[float(i), 0.0, 0.0] for i in range(5)]
    cube_pc = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    assert classify_point_clouds([line_pc, cube_pc], ["line", "cube"], [line_pc, cube_pc], ["line", "cube"]).metrics["accuracy"] == 1.0
    with pytest.raises(ValidationError):
        extract_voxel_features([[[1.0, 2.0]], [[1.0]]])

    # 4D spatiotemporal shape validation & atomic checkpoint resume
    vol_a = [[[1.0, 1.0], [1.0, 1.0]]]
    vol_b = [[[5.0, 5.0], [5.0, 5.0]]]
    ck = tmp_path / "st4d.ckpt.json"
    st_res = analyze_spatiotemporal_4d([vol_a, vol_a, vol_b, vol_a], z_threshold=1.0, checkpoint_path=ck)
    assert ck.is_file() and st_res.metrics["timesteps"] == 4
    with pytest.raises(ValidationError):
        analyze_spatiotemporal_4d([vol_a, [[[1.0]]]])

    # Cross-modal fusion missing-modality fallback & strict contract checks
    tr_m = {"text": [[1.0, 0.0], [0.0, 1.0]], "img": [[1.0, 0.0], [0.0, 1.0]]}
    te_m = {"text": [[1.0, 0.0], None], "img": [None, [0.0, 1.0]]}
    cm = fuse_multimodal_classify(tr_m, ["a", "b"], te_m, ["a", "b"], fusion="hybrid")
    assert cm.metrics["accuracy"] == 1.0 and cm.metrics["missing_modality_samples_handled"] == 2
    assert cross_modal_retrieval([[1.0, 0.0], [0.0, 1.0]], [[0.9, 0.1], [0.1, 0.9]], top_k=1)["recall_at_k"] == 1.0
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr_m, ["a", "b"], {"text": [[1.0, 0.0]]})
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr_m, ["a", "b"], {"text": [[1.0, 0.0]], "img": [[1.0, 0.0], [0.0, 1.0]]})
    with pytest.raises(ValidationError):
        fuse_multimodal_classify(tr_m, ["a", "b"], {"text": [[1.0, 0.0, 0.0]], "img": [[1.0, 0.0]]})
