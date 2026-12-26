"""End-to-end integration tests for FULL neural providers, dependency honesty & Classic isolation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

from amde_v75.core import ValidationError
from amde_v8.capability_registry import build_default_capability_registry
from amde_v8.modalities.neural_providers import (
    TorchvisionMobileNetV3SmallProvider,
    TorchvisionResNet18Provider,
)


def test_registry_reports_missing_neural_deps_honestly() -> None:
    reg = build_default_capability_registry()
    has_tf = importlib.util.find_spec("transformers") is not None
    for cid in ("amde.v8.neural.text.hf_transformer", "amde.v8.neural.audio.wav2vec2"):
        cap = reg.get(cid)
        dep = reg.probe_dependencies(cap)
        assert "transformers" in cap.required_deps
        if not has_tf:
            assert dep["runnable"] is False
            assert dep["required_deps"]["transformers"] is False


def test_classic_core_runs_with_torch_and_transformers_blocked() -> None:
    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in ('torch', 'torchvision', 'transformers'):\n"
        "            raise ImportError(f'blocked {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from amde_v8.capability_registry import build_default_capability_registry\n"
        "from amde_v8.algorithm_ecosystem import run_oof_weighted_regression_ensemble\n"
        "reg = build_default_capability_registry()\n"
        "assert len(reg.query(allowed_profiles=('classic',))) >= 5\n"
        "import numpy as np\n"
        "X = np.linspace(-1, 1, 40).reshape(20, 2)\n"
        "y = X[:, 0] ** 2 + X[:, 1]\n"
        "res = run_oof_weighted_regression_ensemble(['ridge', 'extra_trees'], X[:14], y[:14], X[14:], y[14:], n_splits=2, seed=42)\n"
        "assert res['rmse'] >= 0.0\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0


def test_offline_cached_torchvision_cnn_e2e() -> None:
    ckpt_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    if not (ckpt_dir / "mobilenet_v3_small-047dcff4.pth").is_file():
        pytest.skip("MobileNetV3-Small cached weights not present in offline environment")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    # Build two structurally distinct RGB patterns (horizontal stripes vs checkerboard)
    h, w = 224, 224
    stripes = torch.zeros(3, h, w)
    for y in range(h):
        if (y // 16) % 2 == 0:
            stripes[:, y, :] = 1.0
    checker = torch.zeros(3, h, w)
    for y in range(h):
        for x in range(w):
            if ((y // 16) + (x // 16)) % 2 == 0:
                checker[:, y, x] = 1.0
    batch = torch.stack([stripes, checker], dim=0)

    prov = TorchvisionMobileNetV3SmallProvider(pretrained=True)
    out1 = prov.run(batch, task="classification")
    out2 = prov.run(batch, task="classification")
    assert out1["pretrained_weights_loaded"] is True
    assert out1["top_class_ids"] == out2["top_class_ids"]
    assert out1["top_probs"] == out2["top_probs"]
    # Single-sample batch support
    out_single = prov.run(batch[:1], task="classification")
    assert len(out_single["top_class_ids"]) == 1
    with pytest.raises(ValidationError):
        prov.run(torch.zeros(1, 3, 224, 224), task="unsupported_task")

    if (ckpt_dir / "resnet18-f37072fd.pth").is_file():
        rprov = TorchvisionResNet18Provider(pretrained=True)
        rout = rprov.run(batch[:1], task="classification")
        assert rout["pretrained_weights_loaded"] is True
        assert rout["embedding_dim"] == 1000


def test_offline_cached_wav2vec2_isolated_e2e() -> None:
    hf_py = Path("/tmp/amde_hf_env/bin/python")
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--facebook--wav2vec2-base-960h"
    if not (hf_py.is_file() and cache_dir.is_dir()):
        pytest.skip("Isolated HF env or cached wav2vec2 weights not present")
    code = (
        "import math, os\n"
        "os.environ['HF_HUB_OFFLINE'] = '1'\n"
        "from amde_v8.modalities.neural_providers import HuggingFaceAudioEncoderProvider\n"
        "from amde_v8.modalities import cosine_sim\n"
        "sr = 16000\n"
        "w_a = [0.5 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(sr)]\n"
        "w_b = [0.5 * math.sin(2.0 * math.pi * 445.0 * i / sr) for i in range(sr)]\n"
        "w_c = [0.05 * math.sin(2.0 * math.pi * 3200.0 * i / sr) for i in range(sr)]\n"
        "p = HuggingFaceAudioEncoderProvider(local_files_only=True)\n"
        "p.load(device='cpu')\n"
        "out = p.run([w_a, w_b, w_c], task='embedding')\n"
        "e = out['embeddings']\n"
        "assert out['pretrained_weights_loaded'] is True and out['embedding_dim'] == 768\n"
        "assert cosine_sim(e[0], e[1]) > cosine_sim(e[0], e[2])\n"
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run([str(hf_py), "-c", code], capture_output=True, text=True, env=env, check=True)
    assert proc.returncode == 0


def test_offline_cached_minilm_isolated_e2e() -> None:
    hf_py = Path("/tmp/amde_hf_env/bin/python")
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2"
    if not (hf_py.is_file() and cache_dir.is_dir()):
        pytest.skip("Isolated HF env or cached MiniLM weights not present")
    code = (
        "import os, sys\n"
        "os.environ['HF_HUB_OFFLINE'] = '1'\n"
        "from amde_v8.modalities.neural_providers import HuggingFaceTextEncoderProvider\n"
        "from amde_v8.modalities import cosine_sim\n"
        "p = HuggingFaceTextEncoderProvider(local_files_only=True)\n"
        "p.load(device='cpu')\n"
        "out = p.run(['random forests average decision trees', 'ensemble of trees averages predictions', 'opera music symphony'], task='embedding')\n"
        "e = out['embeddings']\n"
        "assert out['pretrained_weights_loaded'] is True\n"
        "assert cosine_sim(e[0], e[1]) > cosine_sim(e[0], e[2])\n"
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "PYTHONPATH": "src", "HF_HUB_OFFLINE": "1"}
    proc = subprocess.run([str(hf_py), "-c", code], capture_output=True, text=True, env=env, check=True)
    assert proc.returncode == 0
