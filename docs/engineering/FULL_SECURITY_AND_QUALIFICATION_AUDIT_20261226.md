# FULL Profile Security & Qualification Audit (`2026-12-26`)

## 1. Live OSV.dev & PyPI Advisory Verification

Verified directly against `https://api.osv.dev/v1/query` and `https://pypi.org/pypi/<pkg>/json` on `2026-12-26`:

| Package & Version | Advisory | Latest Upstream | Fixed Version | Classification |
|---|---|---|---|---|
| `lightgbm==4.7.0` (PyPI, optional) | `GHSA-fhjh-xqqj-cjf5` / `CVE-2026-92786` | `4.7.0` | **None (`[]`)** | **Unresolved upstream; not applicable to AMDE code path** (crafted text model files / SHAP `pred_contrib` never invoked; AMDE only fits fresh in-memory arrays) |
| `pillow==13.0.0` (PyPI, optional) | `GHSA-rr9w-vmjp-9cg9` / `CVE-2026-137940` | `13.0.0` | **None (`[]`)** | **Unresolved upstream; mitigated & not applicable** (`optional_providers.py` strictly calls `convert("RGB").resize()`, never `PIL.ImageMath`; `neural_providers.py` is tensor-native) |
| `paste==1.0.15` (crates.io, legacy root `Cargo.lock`) | `RUSTSEC-2024-0436` | `1.0.15` (unmaintained) | **None (`[]`)** | **Unresolved informational notice** (transitive dep of `metal 0.31.0` in untouched `v7.1.1` root lockfile; `amde_v75_core` has `0` advisories) |
| `setuptools==78.1.0` (isolated `/tmp/amde_hf_env` only) | `PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w` | `84.2.1` | Upgrade available | **Isolated optional env only** (`torch`, `transformers`, `tokenizers`, `huggingface-hub`, `safetensors` all had `0` advisories) |

No dependency pins were blindly upgraded (no upstream fix exists for `lightgbm`/`pillow`/`paste`).

## 2. Runtime Safety & Artifact Signing Posture

- **Unprivileged memory-limit enforcement:** `memory_limit_enforced: false` (advisory only inside `ResourceControllerV2`; strict enforcement uses external `/proc` process-group `VmRSS` watchdog in benchmark harnesses).
- **Artifact signing status:** `UNSIGNED_SHA256_VERIFIED_ONLY` (not cryptographically signed via Sigstore/Cosign or GPG).
- **Optional dependency isolation:** `amde.v8.neural.text.hf_transformer` and `amde.v8.neural.audio.wav2vec2` declare `required_deps=("torch", "transformers")` and accurately report `runnable=False` when `transformers` is absent. Classic core runs with `torch`/`torchvision`/`transformers` blocked.

## 3. Honest FULL Profile Modality Status (`19` Registered Capabilities)

- **Pretrained weights verified offline & tested E2E (`INTEGRATION_TESTED`):** `MobileNetV3-Small` (ImageNet-1K), `ResNet-18` (ImageNet-1K), `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0, `HF_HUB_OFFLINE=1` isolated).
- **Lazy adapters only (no weights downloaded/benchmarked):** `ViT-B/16`, `facebook/wav2vec2-base-960h` (`UNIT_TESTED`).
- **Non-neural baselines only (NOT neural capabilities):** `video` (motion energy), `graph` (`SimpleGraph`), `spatial_3d`, `spatiotemporal_4d` (stdlib/chunked engine), `optional_providers.torch_cpu_linear_embedding` (random projection).
- **FULL `QUALIFIED` count:** **`0/19`** (honestly unchanged — `3 INTEGRATION_TESTED`, `16 UNIT_TESTED`).
