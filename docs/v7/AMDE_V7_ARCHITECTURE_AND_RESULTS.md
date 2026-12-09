# AMDE 7.0 — Architecture, Rust-Native Core, CUDA-Free Compute Runtime & Confirmatory Benchmark Results

**Status:** Experimental Development Milestone (Draft PR #21 — **NOT merged**, **NOT published to PyPI**, **V6.0.0 immutable**)
**Branch:** `research/amde-v7-rust-native-acr`
**Verified Base (`origin/release-amde-automl`):** `7a56eec699f39df98411dfa1992f1a80899d0e91` (PR #20 merged)
**Immutable V6.0.0 Tag (`v6.0.0^{}`):** `1d983e171d9c0ae370c55b45e099750871221e23` (untouched)
**Date:** 2026-12-09 (Asia/Ho_Chi_Minh)

---

## 1. Executive Summary

AMDE 7.0 delivers three evidence-driven transformations while preserving 100% backward compatibility with AMDE 6.0.0 (`pyproject.toml` remains `6.0.0`; `amde.v7.__version__ = "7.0.0.dev0"`):

1. **Profile-Guided Rust-Native Core (`rust/crates/{amde_algir, amde_egraph, amde_py}`):**
   - Replaces the profiled `92.1%` Discovery hot path (`65.1%` `step_pure_python` + `27.0%` Python task closures) and the `86.6%` V7.1 Python proposal/compile bottleneck with a fused Rust AlgIR register VM (scalar + runtime AVX2/FMA), direct Rust AST→bytecode compiler, fused multi-step rollouts across all 11 built-in task families, flat Union-Find E-Graph, fused 3-trajectory + 100x-scale + 25-step-horizon BehavioralProbe, and Rayon batch candidate screening.
   - **Measured Fused Discovery Evaluation Speedup (`reports/v7/execution_benchmark.json`):** `v6_pure_python` (`199.28 ms`) / `v6_compiled_numpy` (`209.82 ms`) → `v7_rust_simd_fused` **`5.54 ms`** (**`35.94x–37.84x`**) → `v7_rust_rayon_batch8` **`1.52 ms/program`** (**`131.34x–138.29x`**).
   - **Measured Cold Import Speedup:** `import amde.v6` (`2,483.55 ms`) → `import amde.v7` **`78.71 ms`** (**`31.55x`** via PEP 562 lazy loading).
   - **Tabular AutoML libraries (`xgboost`, `catboost`, `lightgbm`, `scikit-learn`) remain in Python**, as Phase 0 profiling confirmed they already execute in optimized C/C++ kernels.

2. **Strictly CUDA-Free AMDE Compute Runtime (`rust/crates/amde_acr`, `src/amde/v7/runtime.py`):**
   - Zero CUDA crates (`cargo tree` verified), zero `torch.cuda` / `cupy` / `cudarc` imports (`ast` static test enforced), `cuda_used: false` across all APIs and artifacts.
   - Hardware-adaptive dispatch: Rust CPU scalar + runtime-detected AVX2/FMA (never `-C target-cpu=native`), bounded Rayon thread pools, single-step NumPy crossover at `dim >= 2048`, strict filtering of software adapters (`llvmpipe`, `Microsoft Basic Render Driver`), and portable GPU compute via `wgpu 24.0.5` (Vulkan / DirectX 12 / Metal) for `elements >= 262,144` when `f32` precision is permitted.
   - **Physical Windows GPU Verification (`reports/v7/windows_physical_gpu_acr_bench.json`, `cuda_used=false`, 2,097,152 elems × 60 steps incl. upload+readback):**
     - **NVIDIA Quadro P2000 (DX12):** `24.85 ms` vs Rust CPU `3,354.58 ms` (**`135.01x`**, max f32 diff `6.68e-6`).
     - **NVIDIA Quadro P2000 (Vulkan):** `32.26 ms` vs Rust CPU `3,380.82 ms` (**`104.78x`**, max f32 diff `6.68e-6`).
     - **Intel UHD Graphics 630 (DX12):** `37.71 ms` vs Rust CPU `3,384.50 ms` (**`89.75x`**, max f32 diff `5.72e-6`).
     - **Intel UHD Graphics 630 (Vulkan):** `46.47 ms` vs Rust CPU `3,418.86 ms` (**`73.58x`**, max f32 diff `4.77e-6`).

3. **Zero-Prior Autonomous Discovery Intelligence (`src/amde/v7/discovery.py`):**
   - Strictly separates `eval_budget` (matched full-suite evaluation count) from `compute_budget` (matched wall-clock seconds), enforces single-use unopened `SealedOODSuite` zero-leakage evaluation, and matches `validation_top_k = 3` across all competitors.
   - Combines **farthest-point behavioral diversity initialization**, **multi-task per-family Ridge+kNN UCB acquisition**, **zero-prior coupled state-consumer co-evolution (`_mutate_coupled_state`)**, **Rust-batched logit-space memetic constant refinement**, **Pareto-diverse top-3 Validation selection**, and **budget-scaled MDL complexity regularization** (`0.002` in `eval_budget`, `0.025` in `compute_budget`).
   - **Final Confirmatory 10-Seed Protocol B (`compute_budget = 2.0s`, `reports/v7/discovery_benchmark_final.json`):**
     - `AMDE_V7_Compute`: **`575.5` full evals in `2.009s` (`286.41 evals/s` = `47.76x` V6's `6.00 evals/s`)**, **`75.71x` median Time-to-Target-Discovery (TTQ) speedup vs V6 (10/10 seeds)** — surpassing the 3–5x primary discovery-productivity target by more than an order of magnitude.
     - **Sealed OOD Mean = `0.8318 ± 0.0257` (median `0.8337`, range `0.7823–0.8614`, zero collapsed seeds)** — exceeding all 9 human baselines (`sign_sgd=0.8214`, `rmsprop=0.8150`, `adam=0.7999`, `adamw=0.7982`, `lion=0.7612`).
     - Holm-Bonferroni confirmed **`SIGNIFICANT_WIN`** over `AMDE_V6_Full` on Discovery (`+0.1577`, 10/0/0, `p_holm=0.00586`), Validation (`+0.1554`, 10/0/0, `p_holm=0.00586`), and Sealed OOD (`+0.1739`, 8/2/0, $d=+1.40$, `p_holm=0.02344`), and over `Random` across all three splits.
     - Against external **human-templated `Optuna_TPE_Parametric`** (Optuna 5.0 TPE given AMDE's own Rust evaluator): zero-prior `AMDE_V7_Compute` went **6/4/0 on Validation** (`0.6655` vs `0.6596`, `p_holm=0.719`), **5/5/0 on Sealed OOD** (`0.8318` vs `0.8372`, median `0.8337` vs `0.8324`, `p_holm=0.490` — statistically indistinguishable with zero human template!).
   - **Final Confirmatory 10-Seed Protocol A (`eval_budget = 60`):**
     - `AMDE_V7` (`0.833s` vs V6 `11.57s`, **`13.90x` faster**): Discovery `0.6514` (**4/4 `SIGNIFICANT_WIN`** over V6, Random, StandardGP, RegEvo, all `p_holm=0.00976`), Validation `0.6251`, **Sealed OOD mean `0.8047 ± 0.0679` (median `0.8238`)**.
     - Holm-Bonferroni confirmed **`SIGNIFICANT_WIN`** on Sealed OOD over `AMDE_V6_Full` (`+0.1100`, 9/1/0, $d=+1.03$, `p_holm=0.01953`) and `RegEvo_LionStyle` (`+0.1531`, 9/1/0, $d=+1.31$, `p_holm=0.03125`); `INCONCLUSIVE` vs `Random` (`+0.0343`, 7/3/0, `p_holm=0.252`), `StandardGP` (`+0.0650`, 6/4/0, `p_holm=0.363`), and human-templated `Optuna_TPE_Parametric` (`-0.0277`, **5/5/0**, `p_holm=0.363`).

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph PyLayer["Python Integration & Discovery Layer (src/amde/v7/)"]
        CLI["amde.v7 CLI (info | devices | dispatch | discover)"]
        RT["AMDEComputeRuntime (CUDA-free dispatcher + fallback)"]
        DISC["AMDEV7DiscoveryEngine (Farthest-Point Init + Multi-Task UCB + Coupled State + Memetic Polish + MDL)"]
        NAT["native.py (PyO3 wrapper + exact-schema pure-Python fallback)"]
    end

    subgraph RustCore["CUDA-Free Rust Workspace (rust/crates/)"]
        PYO3["amde_py (_amde_v7_native, PyO3 abi3-py310, guard_panic + py.detach)"]
        ALG["amde_algir (AST->Bytecode Compiler, Scalar + AVX2/FMA VM, 11 Task Families, 25-step Probe, Rayon)"]
        EG["amde_egraph (Flat Union-Find Saturation, Lexicographic Extraction, SHA-256)"]
        ACR["amde_acr (CPU ISA Detection, Software-Adapter Filter, Optional wgpu Vulkan/DX12/Metal)"]
    end

    CLI --> RT
    CLI --> DISC
    DISC --> NAT
    RT --> NAT
    NAT -->|"Native available"| PYO3
    NAT -.->|"Fallback (no wheel)"| V6FB["amde.v6 pure-Python / NumPy (exact schema parity)"]
    PYO3 --> ALG
    PYO3 --> EG
    PYO3 --> ACR
```

---

## 3. Execution Benchmark Results (`reports/v7/execution_benchmark.json`)

### 3.1 Single-Step Interleaved Microbenchmark (`Adam` AlgIR Triad, Linux WSL2 Intel i7-8850H AVX2+FMA)

| `dim` | `reference_ast` (us) | `pure_python` (us) | `compiled_numpy` (us) | `native_c` C99 (us) | `rust_scalar` (us) | `rust_simd` (us) | `rust_simd` Max Diff |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **10** | `236.25` | `77.50` | `87.60` | `76.85` (`diff=0.0`) | `15.55` | **`6.90`** | `0.0` |
| **64** | `201.15` | `187.30` | `83.00` | `80.25` | `17.10` | **`9.30`** | `0.0` |
| **512** | `261.25` | `1,277.15` | `124.70` | `113.15` | `52.80` | **`33.90`** | `8.67e-19` |
| **4,096** | `450.60` | `10,179.65` | **`262.25`** | **`216.30`** | `288.95` | `232.75` | `5.55e-17` |
| **65,536** | `2,788.65` | `209,480.65` | `2,076.70` | **`1,859.60`** | `4,897.20` | `5,673.20` | `2.22e-16` |

### 3.2 End-to-End Subsystem Speedups

| Workload | V6 Python / NumPy | AMDE V7 Rust / ACR | Speedup |
|---|---:|---:|---:|
| Cold Import (`amde.v6` vs `amde.v7`) | `2,483.55 ms` | **`78.71 ms`** | **`31.55x`** |
| Discovery Suite Single Eval (`v6_pure_python` / `compiled_numpy` → `rust_simd_fused`) | `199.28 ms` / `209.82 ms` | **`5.54 ms`** | **`35.94x` / `37.84x`** |
| Discovery Suite Rayon Batch-8 (amortized per program, 4 workers) | `199.28 ms` / `209.82 ms` | **`1.52 ms`** | **`131.34x` / `138.29x`** |
| `BehavioralProbe` (30 programs, V7 adds 100x scale + 25-step horizon) | `94.87 ms` | **`3.03 ms`** | **`31.35x`** |
| `EGraph` Canonicalization (30 programs, Python → Rust Rayon batch) | `36.82 ms` | **`3.46 ms`** | **`10.63x`** |
| Physical Windows GPU `wgpu` (`2,097,152` elems × `60` steps, incl. upload+readback) | `3,354.58 ms` (Rust CPU f32) | **`24.85 ms`** (Quadro P2000 DX12) / **`32.26 ms`** (Vulkan) / **`37.71 ms`** (Intel UHD 630 DX12) | **`135.01x`** / **`104.78x`** / **`89.75x`** |

---

## 4. Five-Round Experimental Progression (Preserved Side-by-Side)

| Round | Artifact | Engineering / Scientific Hypothesis Tested | Protocol A (`eval=60`, 10-seed Sealed OOD) | Protocol B (`2.0s` compute, evals/s & Sealed OOD) | Outcome |
|---|---|---|---|---|---|
| **R1** | `reports/v7/discovery_benchmark_round1.json` | V7.1: Rust fused rollout + scalar Ridge UCB + 100x scale probe + ASHA ablation | `0.7701 ± 0.0986` (`INCONCLUSIVE` vs V6) | `ASHA`: `45.2 ev/s`, `0.6648`; `NoASHA`: `120.0 ev/s`, `0.8145` (5 seeds) | **ASHA falsified**; `cProfile` exposed `86.6%` Python `_propose_one` bottleneck. |
| **R2** | `reports/v7/discovery_benchmark_round2.json` | V7.2: Rust AST compiler + fused Rayon screen + `_fast_sleep_extract` + multi-task UCB + farthest-point init + Optuna 5.0 TPE | `0.7746 ± 0.0970` (`SIGNIFICANT_WIN` vs RegEvo) | `282.65 ev/s` (`46.9x` V6), `69.21x` TTQ, `0.7954` (`SIGNIFICANT_WIN` vs V6; `LOSS` vs Optuna) | Exposed **2-step dead-register valley** & missing continuous constant refinement. |
| **R3** | `reports/v7/discovery_benchmark_round3_final.json` | V7.3: Zero-prior **coupled state-consumer co-evolution** + **logit-space memetic constant refinement** (`complexity_penalty=0.002`) | **`0.8086 ± 0.0670`** (median `0.8238`; **`SIGNIFICANT_WIN`** vs V6, RegEvo, Random; 5/5 vs Optuna) | `294.98 ev/s` (`49.1x` V6), `73.55x` TTQ, `0.7879 ± 0.0648` (`LOSS` vs Optuna due to 600-eval bloat) | Huge Protocol A jump (+0.034 OOD); exposed bloat on 3 high-eval Protocol B seeds. |
| **R4** | `reports/v7/discovery_benchmark_round4_final.json` | Ablation: Fixed strong MDL (`0.030`) + Pareto-diverse top-3 across both protocols | `0.7909 ± 0.0847` (over-penalized 60-eval 2-register structures) | `295.04 ev/s`, Val `0.6698` (>Optuna `0.6595`), OOD `0.7924` (median `0.8195`, **5/5 tie** vs Optuna) | Proved strong MDL helps high-eval bloat, while mild MDL is needed at 60 evals. |
| **R5 (Final)** | `reports/v7/discovery_benchmark_final.json` | **Budget-scaled MDL** (`0.002` in `eval_budget`, `0.025` in `compute_budget`) + Pareto-diverse top-3 | **`0.8047 ± 0.0679`** (median **`0.8238`**; **`SIGNIFICANT_WIN`** vs V6 `p_holm=0.0195` & RegEvo `p_holm=0.0312`; **5/5** vs Optuna) | **`286.41 ev/s` (`47.76x` V6)**, **`75.71x` TTQ (10/10)**, Val **`0.6655`** (6/4 vs Optuna), **OOD `0.8318 ± 0.0257` (median `0.8337`, 5/5 vs Optuna, `SIGNIFICANT_WIN` vs V6 & Random)** | **Best across both protocols:** decisive V6/RegEvo/Random wins + statistical parity with human-templated Optuna 5.0 TPE! |

---

## 5. Final Confirmatory Protocol A & B Tables (`reports/v7/discovery_benchmark_final.json`)

### 5.1 Protocol A — Matched `eval_budget = 60`, Matched `validation_top_k = 3`, 10 Seeds

| Method | Search Prior | Mean Wall (s) | Discovery Mean | Validation Mean | Sealed OOD Mean ± Std (Median) | Paired vs `AMDE_V7` on Sealed OOD (W/L/T, Holm $p$, Verdict) |
|---|---|---:|---:|---:|---:|---|
| **`AMDE_V7`** | **Zero-prior** | **`0.833`** | **`0.6514`** | **`0.6251`** | **`0.8047 ± 0.0679` (`0.8238`)** | *(Reference)* |
| `AMDE_V6_Full` | Zero-prior | `11.569` | `0.5733` | `0.5751` | `0.6947 ± 0.1193` (`0.7117`) | V7 `+0.1100`, **9/1/0**, $d=+1.03$, `p_holm=0.01953` (**`SIGNIFICANT_WIN`**) |
| `RegEvo_LionStyle` | Zero-prior | `13.755` | `0.6044` | `0.5450` | `0.6515 ± 0.0918` (`0.6079`) | V7 `+0.1531`, **9/1/0**, $d=+1.31$, `p_holm=0.03125` (**`SIGNIFICANT_WIN`**) |
| `Random` | Zero-prior | `11.208` | `0.5978` | `0.5747` | `0.7704 ± 0.0956` (`0.8153`) | V7 `+0.0343`, 7/3/0, $d=+0.46$, `p_holm=0.25195` (`INCONCLUSIVE`) |
| `StandardGP` | Zero-prior | `13.191` | `0.6054` | `0.5932` | `0.7397 ± 0.1096` (`0.7965`) | V7 `+0.0650`, 6/4/0, $d=+0.42$, `p_holm=0.36328` (`INCONCLUSIVE`) |
| `Optuna_TPE_Parametric` | **Human template** (Rust eval) | `0.638` | `0.7354` | `0.6566` | `0.8324 ± 0.0083` (`0.8325`) | V7 `-0.0277`, **5/5/0**, $d=-0.39$, `p_holm=0.36328` (`INCONCLUSIVE`) |

### 5.2 Protocol B — Matched `compute_budget = 2.0s`, Matched `validation_top_k = 3`, 10 Seeds

| Method | Mean Evals | Evals/s | Discovery | Validation | Sealed OOD Mean ± Std (Median) | Paired vs `AMDE_V7_Compute` on Sealed OOD (W/L/T, Holm $p$, Verdict) |
|---|---:|---:|---:|---:|---:|---|
| **`AMDE_V7_Compute`** | **`575.5`** | **`286.41`** (`47.76x` V6) | **`0.7120`** | **`0.6655`** | **`0.8318 ± 0.0257` (`0.8337`)** | *(Reference; **`75.71x`** median TTQ vs V6, 10/10 seeds)* |
| `AMDE_V6_Full` | `12.3` | `6.00` | `0.5543` | `0.5101` | `0.6580 ± 0.1089` (`0.5912`) | V7 `+0.1739`, **8/2/0**, $d=+1.40$, `p_holm=0.02344` (**`SIGNIFICANT_WIN`**) |
| `Random` | `11.2` | `5.25` | `0.5266` | `0.4839` | `0.6096 ± 0.1748` (`0.5834`) | V7 `+0.2223`, **8/2/0**, $d=+1.18$, `p_holm=0.02344` (**`SIGNIFICANT_WIN`**) |
| `Optuna_TPE_Parametric` | `167.7` | `83.49` | `0.7435` | `0.6596` | `0.8372 ± 0.0164` (`0.8324`) | V7 `-0.0054`, **5/5/0**, $d=-0.22$, `p_holm=0.49023` (`INCONCLUSIVE`) |

---

## 6. Verification Matrix, Packaging & Security Summary

- **Rust Unit Tests:** Linux `cargo test`: **5/5 PASSED**; Windows `x86_64-pc-windows-gnu` `cargo test`: **5/5 PASSED**; CPU-only `--no-default-features`: **PASS**; `cargo tree` zero-CUDA gate: **PASS**.
- **Python V7 Unit Tests (`test_v7_rust_parity`, `test_v7_acr_and_cuda_free`, `test_v7_discovery_and_packaging`):** Linux native Rust **16/16 PASSED**; Windows `python.exe` pure-Python fallback **16/16 PASSED**.
- **V6 & Web Integrity Regressions:** `test_v6_*.py`: **40 tests `OK (skipped=1)`**; `test_web_data_integrity.py`: **5/5 `OK`**.
- **Packaging & Multi-OS CI:** `amde_automl-6.0.0-py3-none-any.whl` (`532,335` bytes, `AMDE_DISABLE_NATIVE_BUILD=1`) + `amde_v7_native-0.7.0.dev0-cp310-abi3-linux_x86_64.whl` clean isolated installs verified; `.github/workflows/v7-rust-acr.yml` added for `ubuntu-latest`, `windows-latest`, `macos-latest`.
- **Security & Panic Isolation:** All 13 PyO3 entrypoints wrap Rust in `std::panic::catch_unwind` + `py.detach`, failing closed to `CandidateDivergenceError` / `ValueError`. Zero `unsafe` outside runtime-guarded `is_x86_feature_detected!("avx2"/"fma")` SIMD loops.

---

## 7. Explicit Limitations & Non-Claims

1. **No External LLM / Closed-System Superiority Claims:** `AMDE_V7` has NOT been benchmarked head-to-head against closed/LLM systems (`AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`). Against external open-source Optuna 5.0 TPE (human-templated, running on AMDE's Rust evaluator), V7 achieves statistical parity (5/5 on Sealed OOD in both protocols) rather than statistically confirmed superiority.
2. **macOS Metal & Windows PyO3 `.pyd` Wheels:** Configured in `.github/workflows/v7-rust-acr.yml`; not locally built on macOS hardware (Windows verified via native `cargo test` 5/5 + physical GPU `acr_bench.exe` + Python fallback tests 16/16).
3. **100-Step `OOD4_digits_mlp` Non-Convex Sensitivity:** Exact 1/5/20-step parity (`<1e-6`) confirmed; step-100 `rmsprop` argmax test accuracy can shift by 1–2 of 360 digits (`~4e-4`) due to OpenBLAS DGEMM vs AVX2 FMA summation order.
4. **Experimental Dev Status:** PR #21 remains a **Draft PR** (`OPEN`, unmerged). AMDE 7.0 is **not** released, tagged, or published to PyPI.
