# AMDE V7 — Omega Phase 0 Forensic Baseline Audit

**Date:** 2026-12-10  
**Branch:** `research/amde-v7-rust-native-acr`  
**HEAD:** `ff4c195cfce259bd927935ac8b1d16d0d1ae02ce`  
**Base (`origin/release-amde-automl`):** `7a56eec699f39df98411dfa1992f1a80899d0e91`  
**Immutable Stable Tag (`v6.0.0`):** `1d983e171d9c0ae370c55b45e099750871221e23`  
**Package Version (`pyproject.toml`):** `6.0.0`

---

## 1. Verified Git, CI & Protection Status

- **Working Tree:** Clean before Omega edits (`ff4c195...`).
- **CI Run `#48320248946` (`AMDE V7 Rust & CUDA-Free ACR CI` on `ff4c195`):**
  - `Rust ACR & Native Wheel (ubuntu-latest, py3.10)`: **success**
  - `Rust ACR & Native Wheel (ubuntu-latest, py3.12)`: **success**
  - `Rust ACR & Native Wheel (windows-latest, py3.10)`: **success**
  - `Rust ACR & Native Wheel (windows-latest, py3.12)`: **success**
  - `Rust ACR & Native Wheel (macos-latest, py3.10)`: **success**
  - `Rust ACR & Native Wheel (macos-latest, py3.12)`: **cancelled**
- **Immutable Baselines Preserved:** `v6.0.0`, `release-amde-automl`, `results/arena/official/*`, `research/v6/artifacts/*`. No remote push, PR merge, PyPI publish, or production deployment is permitted without explicit user authorization.

---

## 2. Verified Physical Hardware & Host Toolchains

### CPU & Host
- **Model:** Intel(R) Core(TM) i7-8850H CPU @ 2.60GHz (Host: 6 physical cores / 12 logical; WSL2 Linux sees 6 logical CPUs = 3C × 2T; 32 GB DDR4).
- **Verified CPU ISA Flags (Linux `lscpu`):** `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`.
- **Absent Local Hardware:** No `avx512f`, no ARM `aarch64` (`NEON`/`SVE`/`SVE2`). Any code written for AVX-512F or ARM NEON/SVE cannot be hardware-executed locally and must be marked `UNVERIFIED` on physical hardware unless executed via CI/remote runner.

### GPUs & Compute APIs
- **Physical NVIDIA Quadro P2000 (4096 MiB, Pascal SM 6.1, driver 582.78, NO Tensor Cores):**
  - Accessible on Windows host via: `wgpu` DX12, `wgpu` Vulkan, OpenCL (`C:\Windows\System32\OpenCL.dll`, Platform 0: `NVIDIA CUDA`), CUDA 12.6 NVRTC (`nvrtc64_120_0.dll`) + CUDA Driver API (`nvcuda.dll`), and WSL2 `libcuda.so.1` (`cuInit=0`, `dev0=Quadro P2000`).
- **Physical Intel UHD Graphics 630:**
  - Accessible on Windows host via: `wgpu` DX12, `wgpu` Vulkan, and OpenCL (`OpenCL.dll`, Platform 1: `Intel(R) OpenCL HD Graphics`).
- **WSL2 Vulkan:** Only Mesa `llvmpipe` software adapter (filtered out by `amde_acr` hardware filter).

### Compilers & Runtimes
- **WSL2 Linux:** Python `3.14.4` (`PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`, `--break-system-packages`), `rustc 1.99.1`, `cargo 1.99.1`, `maturin 1.16.0`, `clang 22.1.8` / `clang++`. No `javac`.
- **Windows Host:** Python `3.12.10` (`numpy 2.5.4`), Python `3.14`, `rustc 1.100.1`, `g++` (MSYS2 UCRT64), `nvcc` 12.6/13.4 (`nvcc --ptx` failed with missing MSVC host tools; NVRTC compiles PTX in-memory cleanly without MSVC). Only JRE `java.exe` (no `javac`).

---

## 3. Codebase Gap Inventory (Omega Requirements vs `ff4c195`)

1. **FFI Zero-Copy & Multi-ISA SIMD (`rust/crates/amde_py`, `rust/crates/amde_algir`):**
   - `algir_step_raw` allocates/copies 6 input `Vec<f64>` buffers + 4 output byte vectors per call (`14+` heap allocations), causing Rust to lose to NumPy/C99 on single-step workloads for `dim >= 2048`. Furthermore, `pyo3::buffer::PyBuffer` is unavailable under `abi3-py310` (`#![cfg(any(not(Py_LIMITED_API), Py_3_11))]`). Safe `PyByteArray` zero-copy with cached `NativeAlgirProgram` workspace eliminates per-step allocations under `abi3-py310`.
   - `amde_algir` currently only implements AVX2+FMA SIMD; lacks SSE4.2 (2-wide f64), runtime-guarded AVX-512F, AArch64 NEON intrinsics, and cached Rayon thread pools.
   - 3 minor Cargo manifest warnings exist (`workspace.package.rust-version`, unused `amde_algir` in `amde_acr`, `serde_json` dependency vs dev-dependency in `amde_algir`).
2. **Heterogeneous CPU + GPU Execution (`rust/crates/amde_acr`, `src/amde/v7/runtime.py`):**
   - Currently dispatches either CPU OR GPU sequentially; lacks genuine simultaneous CPU + GPU partitioned execution (`queue.submit` async GPU compute overlapped with Rayon SIMD CPU computation), calibrated heterogeneous cost model, nested-parallelism coordinator (`ThreadBudgetPolicy`), and physical CUDA vs `wgpu` (DX12/Vulkan) vs OpenCL empirical comparison on the Quadro P2000 & Intel UHD 630.
3. **Five Discovery Tracks (`src/amde/v7/`):**
   - Track 7.1: Lacks cost-aware Value-of-Information selection & diminishing-returns stopping signal.
   - Track 7.2: Lacks semantic behavioral fingerprint index (LSH + cosine verification) and empirical FP/FN collision audit.
   - Track 7.3 (Adversarial Discovery): Not yet implemented (co-evolution of candidates & challenge instances, isolated from validation/OOD).
   - Track 7.4: Lacks typed semantic motif roles & dependency-aware compositional synthesis checking live state register flow.
   - Track 7.5: Lacks traceable SHA-256 hash-chained cross-episode strategy transfer ledger with automatic rollback protection.
4. **Core AutoML Regression Support (`src/amde/wrapper.py`, `src/amde/engine.py`, `src/amde/evaluation/pipeline.py`):**
   - `AMDERegressor` and `DynamicStackingRegressor` do **not** exist.
   - `AMDE4Engine.search()` filters `val_score > 0.0` (line 425), `select_top_diverse_candidates()` filters `val_score > 0.0` (line 236), and `_build_and_fit_single_pipeline()` hardcodes `f_classif` (line 343). All block regression (negative R²/neg_RMSE).
5. **Scientific Integrity, Holdout Governance & Uncontaminated Confirmatory Evaluation:**
   - Rounds 1–5 iteratively tuned V7 hyperparameters using `SealedOODSuite` (`OOD1..OOD8`), meaning `SealedOODSuite` is **development-exposed** and must NOT be presented as an uncontaminated confirmatory holdout.
   - `src/amde/evaluation/sealed.py` (line 1) and `src/amde/wrapper.py` (line 413) use overclaiming `"Cryptographically Token-Gated"` / `"cryptographic SealedHoldoutTest"` wording for an in-process guard.
   - `src/amde/ledger/event_ledger.py` needs standalone JSONL chain verification, audit bundle export with explicit security-boundary claims/non-claims, and HMAC/signature support.
6. **User Adoption & Scientific Communication:**
   - `README.md`, `docs/GETTING_STARTED.md`, `docs/GETTING_STARTED_VI.md`, and `pyproject.toml` metadata need updates for `AMDERegressor`, V7 ACR/Discovery status, reproducible Colab & Kaggle quickstart notebooks (with honest `PENDING` external execution labels), and complete prior-art + benchmark + hash-chained ledger reports.
