"""Focused tests for WP-011/012 domain specialist wrappers, SIGN CSR graph, and neural provider fixes."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from amde_v75.core import ValidationError
from amde_v8.anmc.specialists.domain_modal import AudioSpecialist, Vision2DSpecialist, fuse_calibrated_multimodal
from amde_v8.anmc.specialists.tabular_icl import openfe_lite_generate_features, run_tabicl_quarantined
from amde_v8.anmc.specialists.temporal import TemporalSpecialist
from amde_v8.anmc.specialists.text import TextEmbeddingSpecialist
from amde_v8.modalities.cross_modal import fuse_multimodal_classify
from amde_v8.modalities.graph import SimpleGraph
from amde_v8.modalities.neural_providers import HuggingFaceAudioEncoderProvider, cross_modal_retrieve_and_fuse
from amde_v8.ranking import PointwiseHistGBDTRanker, evaluate_query_groups


def test_cross_modal_retrieve_and_fuse_multi_modality_and_guards() -> None:
    q = [[1.0, 0.0], [0.0, 1.0]]
    g = [[1.0, 0.0], [0.0, 1.0]]
    s2 = [[0.0, 1.0], [1.0, 0.0]]
    s3 = [[0.5, 0.0], [0.0, 0.5]]

    # Trailing weight without matching matrix MUST fail loudly (previously silently ignored!)
    with pytest.raises(ValidationError, match="trailing weights"):
        cross_modal_retrieve_and_fuse(q, g, modality_weights=[0.5, 0.3, 0.2], secondary_scores=s2)

    # Incompatible embedding_space_id MUST fail loudly
    with pytest.raises(ValidationError, match="Incompatible embedding_space_id"):
        cross_modal_retrieve_and_fuse(
            q,
            g,
            query_embedding_space_id="space_a",
            gallery_embedding_space_id="space_b",
        )

    # 3-modality fusion uses all three weights properly
    res = cross_modal_retrieve_and_fuse(
        q,
        g,
        top_k=2,
        modality_weights=[0.2, 0.5, 0.3],
        secondary_scores=s2,
        extra_score_matrices=[s3],
        query_embedding_space_id="shared_v1",
        gallery_embedding_space_id="shared_v1",
    )
    assert res["modality_weights"] == [0.2, 0.5, 0.3]
    assert res["scores_calibrated"] is False
    assert res["embedding_space_id"] == "shared_v1"
    # query 0: g0 = 0.2*1 + 0.5*0 + 0.3*0.5 = 0.35; g1 = 0.2*0 + 0.5*1 + 0.3*0 = 0.50 -> g1 ranked first!
    assert res["rankings"][0][0]["gallery_index"] == 1
    assert math.isclose(res["rankings"][0][0]["score"], 0.5, abs_tol=1e-6)


def test_hf_audio_provider_forwards_pinned_revision() -> None:
    calls: dict[str, list[dict]] = {"proc": [], "model": []}

    class _FakeProc:
        @staticmethod
        def from_pretrained(_mid, **kw):
            calls["proc"].append(kw)
            return object()

    class _FakeNet:
        def to(self, _dev):
            return self

        def eval(self):
            return self

    class _FakeModel:
        @staticmethod
        def from_pretrained(_mid, **kw):
            calls["model"].append(kw)
            return _FakeNet()

    import importlib.machinery
    import sys
    import types

    fake_torch = types.ModuleType("torch")
    fake_torch.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    fake_tf = types.ModuleType("transformers")
    fake_tf.__spec__ = importlib.machinery.ModuleSpec("transformers", None)
    fake_tf.AutoProcessor = _FakeProc  # type: ignore[attr-defined]
    fake_tf.AutoModel = _FakeModel  # type: ignore[attr-defined]
    prov = HuggingFaceAudioEncoderProvider("ntu-spml/distilhubert", local_files_only=True, revision="fa87d96265d6")
    with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf}):
        prov.load(device="cpu")
    assert calls["proc"][0]["revision"] == "fa87d96265d6"
    assert calls["model"][0]["revision"] == "fa87d96265d6"


def test_fuse_calibrated_multimodal_and_space_id_guard() -> None:
    rng = np.random.default_rng(7)
    n_tr, n_cal, n_te = 24, 18, 12
    y_tr = [0] * (n_tr // 2) + [1] * (n_tr // 2)
    y_cal = [0] * (n_cal // 2) + [1] * (n_cal // 2)
    y_te = [0] * (n_te // 2) + [1] * (n_te // 2)

    def _mk(y):
        a = [[float(yi * 2.0 + rng.normal(0, 0.4)), float(rng.normal(0, 0.4))] for yi in y]
        b = [[float(yi * 1.5 + rng.normal(0, 0.4)), float(rng.normal(0, 0.4))] for yi in y]
        return {"text": a, "vision": b}

    tr_m, cal_m, te_m = _mk(y_tr), _mk(y_cal), _mk(y_te)
    with pytest.raises(ValidationError, match="Incompatible embedding_space_id"):
        fuse_multimodal_classify(
            tr_m,
            y_tr,
            te_m,
            y_te,
            embedding_space_ids={"text": "minilm_v1"},
            test_embedding_space_ids={"text": "other_v2"},
        )
    out = fuse_calibrated_multimodal(
        tr_m,
        y_tr,
        cal_m,
        y_cal,
        te_m,
        y_te,
        embedding_space_ids={"text": "minilm_v1", "vision": "conv_v1"},
        test_embedding_space_ids={"text": "minilm_v1", "vision": "conv_v1"},
    )
    assert out["scores_calibrated"] is True
    assert "calibrated_probs" in out["result"].metrics
    assert len(out["result"].metrics["calibrated_probs"]) == n_te


def test_sign_diffusion_features_csr_spmm() -> None:
    g = SimpleGraph(4, [(0, 1), (1, 2), (2, 3)])
    feats = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]]
    res = g.sign_diffusion_features(feats, hops=2)
    assert res["n_nodes"] == 4
    assert res["output_dim"] == 6
    assert len(res["features"]) == 4 and len(res["features"][0]) == 6
    assert res["spmm_backend"] in ("rust", "python_fallback")


def test_domain_specialist_fallbacks_and_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMDE_ANMC_DISABLE", "1")
    ts_res = TemporalSpecialist().forecast([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0, 2.0], horizon=4)
    assert ts_res.backend == "fallback_seasonal_quantile" and ts_res.pretrained_used is False
    assert all(lo <= m <= hi for lo, m, hi in zip(ts_res.q10, ts_res.median, ts_res.q90, strict=True))

    txt_res = TextEmbeddingSpecialist().embed(["hello world", "machine learning"])
    assert txt_res.backend == "fallback_hashed_bow" and txt_res.embedding_dim == 64

    vis_res = Vision2DSpecialist().embed_tensors([[[[0.1, 0.2], [0.3, 0.4]]] * 3])
    assert vis_res.backend == "fallback_channel_stats" and vis_res.pretrained_used is False

    wave = [math.sin(2.0 * math.pi * 440.0 * i / 16000.0) for i in range(512)]
    aud_res = AudioSpecialist().embed_waveforms([wave], sample_rate=16000)
    assert aud_res.backend == "fallback_audio_dsp" and aud_res.pretrained_used is False

    tab_res = run_tabicl_quarantined([[1.0], [2.0]], [0, 1], [[1.5]])
    assert tab_res.available is False and tab_res.reason == "anmc_disabled"

    X_fe, names = openfe_lite_generate_features([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 9.0, 8.0]], max_pairs=4)
    assert len(names) == 4 and len(X_fe[0]) == 7

    from amde_v8.anmc.specialists.tabular_icl import apply_openfe_lite_spec, fit_openfe_lite_spec

    X_tr = [[0.0, 10.0, 1.0], [100.0, 11.0, 1.0], [200.0, 12.0, 1.0]]
    # Test set flips column variance ordering completely; fitted spec MUST keep train pairs unchanged!
    X_te = [[1.0, 0.0, 500.0], [1.0, 200.0, 0.0]]
    spec = fit_openfe_lite_spec(X_tr, max_pairs=3)
    _, tr_names = apply_openfe_lite_spec(X_tr, spec)
    _, te_names = apply_openfe_lite_spec(X_te, spec)
    assert tr_names == te_names
    assert tr_names[0].startswith("f0_") and "_f1" in tr_names[0]


def test_pointwise_hist_gbdt_ranker_opt_in() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(80, 4))
    q = [i // 10 for i in range(80)]
    y = 2.0 * X[:, 0] - X[:, 1]
    rk = PointwiseHistGBDTRanker(max_depth=3, max_iter=25, seed=42).fit(X[:60], y[:60], q[:60])
    preds = rk.predict(X[60:], q[60:])
    metrics = evaluate_query_groups(q[60:], np.maximum(0.0, y[60:]).tolist(), preds.tolist(), k=5)
    assert metrics["ndcg@5"] > 0.6
