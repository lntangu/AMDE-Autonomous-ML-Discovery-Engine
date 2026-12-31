"""Tests for FULL profile SDK-compliant neural modality providers (`PR-010` lazy imports)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from amde_v75.core import ValidationError
from amde_v8.capability_registry import CapabilityRegistry
from amde_v8.modalities.neural_providers import (
    HuggingFaceAudioEncoderProvider,
    HuggingFaceTextEncoderProvider,
    TorchvisionMobileNetV3SmallProvider,
    TorchvisionResNet18Provider,
    TorchvisionViTB16Provider,
    cross_modal_retrieve_and_fuse,
)
from amde_v8.nd_engine import OptionalDependencyMissingError
from amde_v8.sdk import ModalityProvider, ModelProvider, register_modality_provider, register_model_provider


def test_neural_providers_zero_eager_heavy_imports() -> None:
    code = (
        "import sys, amde_v8.modalities.neural_providers as npv; "
        "cat = npv.list_neural_provider_catalog(); "
        "bad = [m for m in ('torch', 'torchvision', 'transformers', 'PIL') if m in sys.modules]; "
        "assert not bad, f'Eager imports: {bad}'; "
        "assert len(cat) >= 8"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert res.returncode == 0


def test_neural_providers_sdk_protocol_and_registry() -> None:
    reg = CapabilityRegistry()
    providers = [
        TorchvisionResNet18Provider(pretrained=False),
        TorchvisionMobileNetV3SmallProvider(pretrained=False),
        TorchvisionViTB16Provider(pretrained=False),
        HuggingFaceTextEncoderProvider(),
        HuggingFaceAudioEncoderProvider(),
    ]
    for p in providers:
        assert isinstance(p, ModelProvider)
        assert isinstance(p, ModalityProvider)
        assert p.manifest.license_name and p.manifest.license_name != "UNKNOWN"
        register_model_provider(reg, p)
        # Re-registering same ID as modality succeeds via replace or validates idempotence
        assert p.manifest.capability_id in {m.capability_id for m in reg.list_all()}
    # Ensure distinct register_modality_provider path works
    reg2 = CapabilityRegistry()
    register_modality_provider(reg2, providers[0])
    assert reg2.list_all()[0].capability_id == "amde.v8.neural.vision.resnet18"


def test_torchvision_cpu_contract_without_network() -> None:
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    tvm = pytest.importorskip("torchvision.models")
    if not (hasattr(tvm, "mobilenet_v3_small") and hasattr(tvm, "MobileNet_V3_Small_Weights")):
        tv_ver = getattr(tv, "__version__", "unknown")
        pytest.skip(
            f"SKIPPED_UNSUPPORTED_CAPABILITY: installed torchvision=={tv_ver} lacks "
            "mobilenet_v3_small / MobileNet_V3_Small_Weights (requires torchvision>=0.16 per [full-vision])"
        )
    prov = TorchvisionMobileNetV3SmallProvider(pretrained=False)
    x = torch.rand(2, 3, 224, 224)
    out = prov.run(x, task="classification")
    assert out["arch"] == "mobilenet_v3_small"
    assert out["pretrained_weights_loaded"] is False
    assert out["optional_neural_provider_used"] is True
    assert out["embedding_dim"] == 1000
    assert len(out["top_class_ids"]) == 2
    assert len(out["top_probs"][0]) == 5
    with pytest.raises(ValidationError):
        prov.predict(torch.rand(2, 1, 64, 64))


def test_missing_transformers_raises_cleanly() -> None:
    import importlib.util

    if importlib.util.find_spec("transformers") is not None:
        pytest.skip("transformers is installed in this environment")
    with pytest.raises(OptionalDependencyMissingError):
        HuggingFaceTextEncoderProvider().load(device="cpu")
    with pytest.raises(OptionalDependencyMissingError):
        HuggingFaceAudioEncoderProvider().load(device="cpu")


def test_cross_modal_retrieve_and_late_fusion() -> None:
    q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    g = [[0.9, 0.1, 0.0], [0.0, 0.95, 0.05], [0.0, 0.0, 1.0]]
    res = cross_modal_retrieve_and_fuse(q, g, top_k=2, modality_weights=[0.7, 0.3], secondary_scores=[[0.9, 0.1, 0.0], [0.0, 0.8, 0.2]])
    assert res["top_k"] == 2
    assert res["rankings"][0][0]["gallery_index"] == 0
    assert res["rankings"][1][0]["gallery_index"] == 1
    with pytest.raises(ValidationError):
        cross_modal_retrieve_and_fuse([], g)
