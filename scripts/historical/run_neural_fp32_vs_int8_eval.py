"""CPU FP32 vs Dynamic INT8 Quantization Benchmark for Cached V8 FULL Neural Providers.

Run inside `/tmp/amde_hf_env/bin/python` (isolated torch + torchvision + transformers).
Honest scope note:
- Uses cached pretrained ImageNet-1K / Apache-2.0 weights offline (`HF_HUB_OFFLINE=1`).
- Measures latency, throughput, peak RSS, and FP32-vs-INT8 embedding cosine / top-1 logit
  agreement. Does NOT claim labeled ImageNet accuracy or LibriSpeech WER!
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import time

import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import torch.nn.functional as F

torch.set_num_threads(2)


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _bench_fn(fn, *, reps: int = 5) -> float:
    fn()  # warmup
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(statistics.median(times)), 2)


def _eval_vision(name: str, builder, batch_shape: tuple[int, ...]) -> dict:
    m_fp32 = builder().eval()
    x = torch.randn(*batch_shape, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        y_fp32 = m_fp32(x)
    ms_fp32 = _bench_fn(lambda: m_fp32(x), reps=5)
    entry = {
        "provider": name,
        "batch_shape": list(batch_shape),
        "fp32_median_ms": ms_fp32,
        "fp32_throughput_per_s": round(batch_shape[0] / max(1e-6, ms_fp32 / 1000.0), 2),
        "rss_mb_after_fp32": _rss_mb(),
    }
    # Dynamic INT8 quantizes Linear layers cleanly (leaves Conv2d in FP32 — reported truthfully!).
    n_lin = sum(1 for m in m_fp32.modules() if isinstance(m, torch.nn.Linear))
    n_conv = sum(1 for m in m_fp32.modules() if isinstance(m, torch.nn.Conv2d))
    try:
        m_int8 = torch.ao.quantization.quantize_dynamic(m_fp32, {torch.nn.Linear}, dtype=torch.qint8)
        with torch.no_grad():
            y_int8 = m_int8(x)
        ms_int8 = _bench_fn(lambda: m_int8(x), reps=5)
        cos = float(F.cosine_similarity(y_fp32.flatten(), y_int8.flatten(), dim=0).item())
        top1_match = float((y_fp32.argmax(dim=1) == y_int8.argmax(dim=1)).float().mean().item())
        entry.update(
            {
                "int8_dynamic_status": "SUPPORTED_LINEAR_ONLY",
                "linear_layers": n_lin,
                "conv2d_layers_left_fp32": n_conv,
                "int8_median_ms": ms_int8,
                "speedup_ratio": round(ms_fp32 / max(1e-6, ms_int8), 3),
                "logit_cosine_fp32_vs_int8": round(cos, 6),
                "top1_agreement_synthetic": round(top1_match, 4),
            }
        )
    except Exception as exc:
        entry["int8_dynamic_status"] = f"UNSUPPORTED:{type(exc).__name__}:{str(exc)[:100]}"
    return entry


def _eval_minilm() -> dict:
    from transformers import AutoModel, AutoTokenizer

    mid = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    m_fp32 = AutoModel.from_pretrained(mid, local_files_only=True).eval()
    texts = [
        "Automated machine learning optimizes tabular pipelines efficiently.",
        "Gradient boosted decision trees excel on heterogeneous tabular datasets.",
        "Conformal prediction provides distribution-free finite-sample intervals.",
        "Survival analysis models censored time-to-event observations.",
    ]
    enc = tok(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        h32 = m_fp32(**enc).last_hidden_state.mean(dim=1)
    ms32 = _bench_fn(lambda: m_fp32(**enc), reps=7)
    m_int8 = torch.ao.quantization.quantize_dynamic(m_fp32, {torch.nn.Linear}, dtype=torch.qint8)
    with torch.no_grad():
        h8 = m_int8(**enc).last_hidden_state.mean(dim=1)
    ms8 = _bench_fn(lambda: m_int8(**enc), reps=7)
    cos = float(F.cosine_similarity(h32, h8, dim=1).mean().item())
    return {
        "provider": "amde.v8.neural.text.hf_transformer (all-MiniLM-L6-v2)",
        "batch_size": len(texts),
        "fp32_median_ms": ms32,
        "int8_dynamic_status": "SUPPORTED_LINEAR_ONLY",
        "int8_median_ms": ms8,
        "speedup_ratio": round(ms32 / max(1e-6, ms8), 3),
        "mean_embedding_cosine_fp32_vs_int8": round(cos, 6),
        "rss_mb_after": _rss_mb(),
    }


def _eval_wav2vec2() -> dict:
    from transformers import Wav2Vec2Model

    mid = "facebook/wav2vec2-base-960h"
    m_fp32 = Wav2Vec2Model.from_pretrained(mid, local_files_only=True).eval()
    g = torch.Generator().manual_seed(7)
    wav = torch.randn(2, 16000, generator=g) * 0.1
    with torch.no_grad():
        h32 = m_fp32(wav).last_hidden_state.mean(dim=1)
    ms32 = _bench_fn(lambda: m_fp32(wav), reps=3)
    m_int8 = torch.ao.quantization.quantize_dynamic(m_fp32, {torch.nn.Linear}, dtype=torch.qint8)
    with torch.no_grad():
        h8 = m_int8(wav).last_hidden_state.mean(dim=1)
    ms8 = _bench_fn(lambda: m_int8(wav), reps=3)
    cos = float(F.cosine_similarity(h32, h8, dim=1).mean().item())
    return {
        "provider": "amde.v8.neural.audio.wav2vec2 (wav2vec2-base-960h)",
        "batch_shape": [2, 16000],
        "fp32_median_ms": ms32,
        "int8_dynamic_status": "SUPPORTED_LINEAR_ONLY",
        "int8_median_ms": ms8,
        "speedup_ratio": round(ms32 / max(1e-6, ms8), 3),
        "mean_embedding_cosine_fp32_vs_int8": round(cos, 6),
        "rss_mb_after": _rss_mb(),
    }


def main() -> int:
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_path = "evidence/neural_fp32_vs_int8_eval_v1.json"
    existing: list[dict] = []
    if os.path.exists(out_path):
        try:
            existing = json.load(open(out_path, encoding="utf-8")).get("results", [])
        except Exception:
            existing = []
    new_results: list[dict] = []
    if group in ("vision", "all"):
        import torchvision.models as tvm

        new_results.extend(
            [
                _eval_vision("mobilenet_v3_small", lambda: tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT), (4, 3, 224, 224)),
                _eval_vision("resnet18", lambda: tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT), (4, 3, 224, 224)),
                _eval_vision("vit_b_16", lambda: tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.DEFAULT), (2, 3, 224, 224)),
            ]
        )
    if group in ("hf", "all"):
        new_results.extend([_eval_minilm(), _eval_wav2vec2()])
    # Merge deterministically by provider name so vision + hf run in their isolated envs cleanly.
    merged = {r["provider"]: r for r in existing}
    for r in new_results:
        merged[r["provider"]] = r
    payload = {
        "schema": "amde-v8-neural-fp32-vs-int8/1.0.0",
        "threads": 2,
        "evidence_scope": "SYNTHETIC_INPUT_FP32_VS_INT8_FIDELITY_AND_SPEED_NOT_LABELED_ACCURACY_OR_WER",
        "results": [merged[k] for k in sorted(merged)],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
