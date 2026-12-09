# AMDE 7.0 — Continuation Checkpoint (Post-Stage B Completion)

> **INSTRUCTION FOR FUTURE AGENT / HUMAN REVIEWER:**
> Read [`docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md`](AMDE_V7_ARCHITECTURE_AND_RESULTS.md) and [`docs/v7/AMDE_V7_DEVELOPMENT_LOG.md`](AMDE_V7_DEVELOPMENT_LOG.md) before modifying V7 code or preparing any future release.

---

## 1. Exact Git & Repository State

| Field | Verified Value |
| :--- | :--- |
| **Repository** | `lntangu/AMDE-Autonomous-ML-Discovery-Engine` |
| **Active Branch** | `research/amde-v7-rust-native-acr` |
| **Stable Base (`origin/release-amde-automl`)** | `7a56eec699f39df98411dfa1992f1a80899d0e91` (PR #20 merged; untouched) |
| **Immutable Tag (`v6.0.0^{}`)** | `1d983e171d9c0ae370c55b45e099750871221e23` (untouched) |
| **Draft Pull Request** | https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21 (`OPEN`, `isDraft: true`, **unmerged**) |
| **`pyproject.toml` version** | `6.0.0` (untouched; `amde.v7.__version__ = "7.0.0.dev0"`) |
| **Historical Evidence** | `results/arena/official/*` and `research/v6/artifacts/*` untouched |

---

## 2. Completed Stage B Engineering & Verification Gates

- [x] **Rust-Native Core:** 4-crate strictly CUDA-free workspace (`amde_algir`, `amde_egraph`, `amde_acr`, `amde_py` PyO3 `abi3-py310`), direct AST→bytecode compiler, fused multi-step rollouts across 11 task families, Rayon batch screening (`screen_candidates_batch_json` + `eval_programs_json_batch`), 5/5 `cargo test` on Linux & Windows (`x86_64-pc-windows-gnu`), `--no-default-features` PASS, zero CUDA crates in `cargo tree`.
- [x] **CUDA-Free ACR & Physical GPU Verification:** Software adapter filtering (`llvmpipe` / WARP excluded), single-step `dim>=2048` NumPy crossover, physical Windows GPU verified (`reports/v7/windows_physical_gpu_acr_bench.json`, `cuda_used=false`: Quadro P2000 DX12 `135.01x` / Vulkan `104.78x`, Intel UHD 630 DX12 `89.75x` / Vulkan `73.58x`).
- [x] **V7 Discovery Engine & 5-Round Scientific Validation:** `AMDEV7DiscoveryEngine` (farthest-point diverse init, multi-task per-family Ridge+kNN UCB, zero-prior coupled state-consumer co-evolution, logit-space memetic constant refinement, Pareto-diverse top-3, budget-scaled MDL). Final confirmatory 10-seed `reports/v7/discovery_benchmark_final.json`: Protocol B `286.41 ev/s` (`47.76x` V6), `75.71x` median TTQ (10/10), Sealed OOD `0.8318 ± 0.0257` (median `0.8337`, `SIGNIFICANT_WIN` vs V6 & Random, 5/5 vs human-templated Optuna 5.0 TPE); Protocol A `0.8047` (`SIGNIFICANT_WIN` vs V6 & RegEvo, 5/5 vs Optuna).
- [x] **Tests, Packaging & CI:** Linux V7 tests 16/16 PASS, Windows Python fallback V7 tests 16/16 PASS, V6 regressions 40 tests (`OK`, 1 expected C99 skip), web integrity 5/5 PASS, V6 `py3-none-any` + V7 `cp310-abi3` isolated wheel installs PASS, `.github/workflows/v7-rust-acr.yml` added, `SHA256SUMS.txt` regenerated & verified.

---

## 3. Remaining Tasks (Future Work — Requires Human Decision / External Infrastructure)

1. **Observe GitHub Actions Multi-OS CI Run** on `.github/workflows/v7-rust-acr.yml` across `ubuntu-latest`, `windows-latest`, and `macos-latest` (including macOS Metal & Windows PyO3 `.pyd` wheel compilation).
2. **Optional Next Research Frontier:** Evaluate `AMDE_V7` inside the official Dockerized AMDE Championship Arena (V3 qualification) and against external open-source evolutionary code discovery systems (`OpenEvolve`, `ShinkaEvolve`) under equal compute/API-cost accounting.
3. **Optional Single-Step Zero-Copy Upgrade:** Replace `tobytes()` in `algir_step_raw` with Python Buffer Protocol / `rust-numpy` read-only slices to push the single-step Rust/NumPy crossover above `dim = 2048`.
4. **Human Review & Release Decision:** Independent review of Draft PR #21; do **not** merge, bump `pyproject.toml` to `7.0.0`, tag, or publish to PyPI until approved by the repository maintainer.
