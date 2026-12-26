"""Workstream D: Real Cross-Modal -> Canonical AMDE Infrastructure E2E Integration Tests.

Connects real cached pretrained neural providers (`MobileNetV3-Small` & `all-MiniLM-L6-v2`
when present) to `cross_modal_retrieve_and_fuse`, downstream `nearest_centroid` prediction,
and the canonical V7.5 foundation (`WalEventLedger`, `ArtifactRegistry`, `ExperimentStore`,
`ResourceControllerV2`, `CapabilityRegistry`). No duplicate SDK interfaces.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from amde_v75.data import ArtifactRegistry, DatasetSpec, ExperimentStore, sha256_bytes
from amde_v75.ledger import WalEventLedger
from amde_v75.resources import ResourceControllerV2
from amde_v8.capability_registry import build_default_capability_registry
from amde_v8.modalities import accuracy, nearest_centroid_fit, nearest_centroid_predict
from amde_v8.modalities.neural_providers import (
    TorchvisionMobileNetV3SmallProvider,
    cross_modal_retrieve_and_fuse,
)


def test_full_cached_image_embedding_to_canonical_experiment_store(tmp_path: Path) -> None:
    ckpt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "mobilenet_v3_small-047dcff4.pth"
    if not ckpt.is_file():
        pytest.skip("MobileNetV3-Small cached weights absent")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    # Build 6 distinct synthetic RGB patterns across 2 classes (stripes vs checkerboard)
    h, w = 224, 224
    imgs, labels = [], []
    for k in range(3):
        im = torch.zeros(3, h, w)
        stride = 8 + k * 8
        for y in range(h):
            if (y // stride) % 2 == 0:
                im[:, y, :] = 1.0
        imgs.append(im)
        labels.append("stripes")
    for k in range(3):
        im = torch.zeros(3, h, w)
        stride = 8 + k * 8
        for y in range(h):
            for x in range(w):
                if ((y // stride) + (x // stride)) % 2 == 0:
                    im[:, y, x] = 1.0
        imgs.append(im)
        labels.append("checker")
    batch = torch.stack(imgs, dim=0)

    prov = TorchvisionMobileNetV3SmallProvider(pretrained=True)
    out = prov.run(batch, task="embedding")
    # Extract raw top-5 probability vectors as lightweight deterministic downstream features
    # (verifying real end-to-end data flow from pretrained CNN -> downstream classifier -> CAS/DB/WAL)
    logits = prov._encode_tensor(batch).cpu().tolist()
    X_tr = [logits[0], logits[1], logits[3], logits[4]]
    y_tr = [labels[0], labels[1], labels[3], labels[4]]
    X_te = [logits[2], logits[5]]
    y_te = [labels[2], labels[5]]
    centroids = nearest_centroid_fit(X_tr, y_tr)
    preds = nearest_centroid_predict(X_te, centroids)
    acc = accuracy(y_te, preds)

    # Cross-modal cosine retrieval over normalized outputs
    ret = cross_modal_retrieve_and_fuse([X_te[0]], X_tr, top_k=2)
    assert len(ret["rankings"][0]) == 2

    # Register through canonical V7.5 ArtifactRegistry + ExperimentStore + WalEventLedger + ResourceControllerV2
    art = ArtifactRegistry(tmp_path / "cas")
    blob = json.dumps({"provider": out["provider"], "preds": preds, "acc": acc, "top_retrieval": ret["rankings"][0]}).encode("utf-8")
    digest = art.put_bytes(blob)
    ok_cas, cnt_cas, _ = art.verify_all()
    assert ok_cas and cnt_cas == 1

    with ExperimentStore(tmp_path / "exp.db") as st:
        ds_sha = sha256_bytes(b"stripes_vs_checker_6")
        st.register_dataset(DatasetSpec("synth_patterns_6", "1.0.0", (6, 3, 224, 224), "float32", ("rgb",), ds_sha))
        st.record_experiment("run_vision_001", "synth_patterns_6", "full_neural_vision", "accuracy", acc, 42, {"pretrained": True}, artifact_sha256=digest)

    with WalEventLedger(tmp_path / "wal.db") as led:
        led.append("evt-vision-001", "experiment_recorded", {"run_id": "run_vision_001", "artifact_sha256": digest})
        ok_wal, count_wal, _ = led.verify_chain_streaming()
        assert ok_wal is True and count_wal == 1

    mem_rep = ResourceControllerV2().verify_enforcement(require_hard_limit=False).to_dict()
    assert "memory_limit_enforced" in mem_rep
    reg = build_default_capability_registry()
    assert reg.get("amde.v8.neural.vision.pretrained").qualification_status == "INTEGRATION_TESTED"


def test_full_cached_text_embedding_retrieval_pipeline_offline(tmp_path: Path) -> None:
    hf_py = Path("/tmp/amde_hf_env/bin/python")
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
    if not (hf_py.is_file() and cache_dir.is_dir()):
        pytest.skip("Isolated HF env or cached MiniLM absent")
    code = (
        "import json, os\n"
        "from pathlib import Path\n"
        "os.environ['HF_HUB_OFFLINE'] = '1'\n"
        "from amde_v75.data import ArtifactRegistry\n"
        "from amde_v8.modalities.neural_providers import HuggingFaceTextEncoderProvider, cross_modal_retrieve_and_fuse\n"
        "p = HuggingFaceTextEncoderProvider(local_files_only=True)\n"
        "p.load(device='cpu')\n"
        "docs = ['boosted trees excel on tabular data', 'classical music concert hall', 'gradient boosting regression']\n"
        "out = p.run(docs, task='embedding')\n"
        "ret = cross_modal_retrieve_and_fuse([out['embeddings'][0]], out['embeddings'][1:], top_k=1)\n"
        "assert ret['rankings'][0][0]['gallery_index'] == 1\n"
        f"art = ArtifactRegistry({str(tmp_path / 'cas')!r})\n"
        "dig = art.put_bytes(json.dumps(ret).encode('utf-8'))\n"
        "assert len(dig) == 64\n"
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"}
    subprocess.run([str(hf_py), "-c", code], capture_output=True, text=True, env=env, check=True)
