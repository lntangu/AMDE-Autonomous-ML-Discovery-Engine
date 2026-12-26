# FULL Profile: Real Pretrained Neural Modality Providers Report

**Implementation:** [`src/amde_v8/modalities/neural_providers.py`](../../src/amde_v8/modalities/neural_providers.py)
**Benchmark artifact:** [`evidence/neural_provider_benchmark_v1.json`](../../evidence/neural_provider_benchmark_v1.json)
**Isolated security scan:** [`evidence/pip_audit_hf_isolated_env.json`](../../evidence/pip_audit_hf_isolated_env.json)
**Tests:** [`tests/test_v8_neural_providers.py`](../../tests/test_v8_neural_providers.py) (`5/5 PASS`)

## 1. Design Contract & Anti-Conflation Guarantee

AMDE strictly distinguishes **real pretrained neural backbones** from format loaders and random projections (`optional_providers.py`):
- Zero heavy imports at module import time (`PR-010`, verified via fresh subprocess test).
- Every provider satisfies both `ModelProvider` and `ModalityProvider` SDK protocols from [`src/amde_v8/sdk.py`](../../src/amde_v8/sdk.py) and validates cleanly via `CapabilityManifest.validate()`.
- Vision providers ingest `[N, 3, H, W]` float tensors directly without invoking `PIL.ImageMath` (defense-in-depth vs `CVE-2026-137940`).
- CPU-first default (`device="cpu"`, `requires_gpu=False`); optional dependencies raise `OptionalDependencyMissingError` when absent.

## 2. Measured Real Pretrained CPU Benchmarks (`2` threads)

| Provider / Model | Modality | License / Terms | Batch | Inference Median (ms) | Throughput | Peak RSS (MB) | Sanity Check |
|---|---|---|---:|---:|---:|---:|---|
| `MobileNetV3-Small` (ImageNet-1K) | `image_2d` (CNN) | BSD-3-Clause code; ImageNet-1K research weights | `4 × 3×224×224` | `40.79` | `98.07 img/s` | `384.02` | `pretrained_weights_loaded: true`, valid softmax top-5 |
| `ResNet-18` (ImageNet-1K) | `image_2d` (CNN) | BSD-3-Clause code; ImageNet-1K research weights | `4 × 3×224×224` | `175.72` | `22.76 img/s` | `455.68` | `pretrained_weights_loaded: true`, valid softmax top-5 |
| `sentence-transformers/all-MiniLM-L6-v2` | `text` (Transformer) | Apache-2.0 (`transformers==5.27.1`, `torch==2.16.0+cpu`) | `3` texts | `18.33` | `163.68 texts/s` | `493.43` | Related cosine `0.5726` > unrelated `0.1988` (`384`-d) |

*Note: Image CNN timing ran on synthetic uniform tensors for latency/RSS/contract verification; labeled natural-image accuracy benchmarking remains a follow-up step.*

## 3. Isolated Security Audit (`/tmp/amde_hf_env`, `40` packages)

`uvx pip-audit` on the isolated HuggingFace text-encoder environment (`evidence/pip_audit_hf_isolated_env.json`):
- **`torch==2.16.0`**, **`transformers==5.27.1`**, **`tokenizers==0.23.3`**, **`huggingface-hub==2.8.0`**, **`safetensors==0.8.0`**: **`0` known vulnerabilities**.
- Transitive build dependency **`setuptools==78.1.0`** flagged (`PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w`); upgrade recommended when pinning production optional-provider lockfiles.

## 4. Remaining Honest Modality Gaps

| Modality | Status | Reason |
|---|---|---|
| `image_2d` (ViT-B/16) | `LAZY_ADAPTER_READY` | Implemented via `TorchvisionViTB16Provider`; weights not downloaded/timed in this run |
| `audio` (`facebook/wav2vec2-base-960h`, Apache-2.0) | `LAZY_ADAPTER_READY` | Implemented via `HuggingFaceAudioEncoderProvider`; `transformers` not installed in default env |
| `video` (temporal/event neural) | `NOT_BUNDLED` | CPU motion-energy baseline only |
| `graph` (GNN) | `NOT_BUNDLED` | `torch_geometric` not installed |
| `spatial_3d` / `spatiotemporal_4d` (neural) | `NOT_BUNDLED` | Stdlib geometric/chunked engine only |
| Cross-modal retrieval & fusion | `UNIT_TESTED` | `cross_modal_retrieve_and_fuse` cosine + weighted late fusion implemented & tested |
