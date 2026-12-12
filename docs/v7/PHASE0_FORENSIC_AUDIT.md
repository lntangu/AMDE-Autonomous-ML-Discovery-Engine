# AMDE 7.0 — Phase Zero Forensic Performance, Architecture & CUDA Audit

**Audit Date:** 2026-12-09  
**Verified Base Commit:** `7a56eec699f39df98411dfa1992f1a80899d0e91` (`origin/release-amde-automl`, PR #20 merged)  
**Branch:** `research/amde-v7-rust-native-acr`  
**Host Hardware:** Intel Core i7-8850H (6 logical / 3 physical cores in WSL2, AVX2 + FMA + BMI2), 11 GiB Linux / 32 GiB host RAM; Windows physical GPUs: GPU0 Intel UHD Graphics 630 (Vulkan 1.3.215), GPU1 NVIDIA Quadro P2000 (Vulkan 1.4.312, driver 582.78, 4096 MiB, Pascal — no Tensor Cores).

---

## 1. Existing Architecture & Target V7 Execution Topology

```mermaid
flowchart TD
    subgraph V6_Baseline["AMDE 6.0 Baseline Architecture (Base: 7a56eec)"]
        PY_E["SE_QDM_Engine (Python loop)"] -->|"per candidate"| PY_EG["EGraph Python Union-Find"]
        PY_E -->|"per candidate (20 steps x 8 dim)"| PY_PR["BehavioralProbe (Python)"]
        PY_E -->|"per candidate x lr x task x step (Python boundary per step!)"| PY_TSK["evaluate_program_on_tasks"]
        PY_TSK -->|"dim<=16"| V6_PY["step_pure_python"]
        PY_TSK -->|"16<dim<4096 (missing on PyPI wheels)"| V6_C["native_c (C99 ctypes/ext)"]
        PY_TSK -->|"dim>=4096"| V6_NP["compiled_numpy"]
        PY_TSK -->|"dim>=65536 (requires torch.cuda/mps)"| V6_CUDA["torch_gpu (CUDA/MPS)"]
    end

    subgraph V7_Target["AMDE 7.0 Target Architecture (PR #21)"]
        V7_PY["amde.v7 (Lazy Python Orchestrator + Fallback)"] -->|"Fused task rollout + Rayon batch"| RS_CORE["rust/amde_algir (Scalar + AVX2/FMA SIMD)"]
        V7_PY -->|"Batch AST canonicalization"| RS_EG["rust/amde_egraph (Flat Union-Find + SHA-256)"]
        V7_PY -->|"Hardware-adaptive CUDA-free dispatch"| ACR["rust/amde_acr (CPU SIMD/Rayon + wgpu Vulkan/DX12/Metal)"]
        V7_PY -->|"UCB Behavioral Surrogate + Stability Objective"| V7_DISC["AMDEV7DiscoveryEngine"]
    end
```

---

## 2. Ranked Python Bottleneck Audit (`cProfile` + `tracemalloc`)

### 2.1 Discovery Engine (`SE_QDM_Engine`, `budget=30`, `seed=11`, `backend=pure_python`, Python `3.14.4`)
Note: `cProfile` adds deterministic call instrumentation overhead (`12.944 s` profiled across `13,910,509` Python function calls); relative bottleneck proportions guide Amdahl's-law optimization:

| Rank | Bottleneck Component | Observed Profile Share | Class | Root Cause | Rust / V7 Target? |
|---:|---|---:|---|---|---|
| **1** | `run_program_on_single_task` -> `step_program` -> `step_pure_python` / `_py_exec_slice` | **`65.1%`** (`8.426 s` cum, `44,463` step calls, `5.10M` `math.isfinite`, `3.43M` `math.fabs`, `179K` `np.array`) | Python interpreter + per-step boundary marshaling | PyPI ships `AMDE_DISABLE_NATIVE_BUILD=1`, disabling `native_c`; even with `native_c`, `step_program` crosses Python <-> native on *every single optimization step* (`~50,000` crossings per 30 evals). | **YES (`P0`)** — Fused in-Rust multi-step task rollout (`rollout_tasks_native`) + AVX2/FMA SIMD (`step_simd`) eliminates per-step Python transitions. |
| **2** | Python task closures `lg(x, step, srng)` on small vectors (`dim=8..44`) | **`27.0%`** (`3.500 s` cum across `720` rollouts) | Python callback + tiny-array NumPy dispatch overhead | Calling Python closures `X @ w`, `np.mean`, `np.clip` per step on `dim=8..11` spends more time in NumPy ufunc dispatch (`195K asarray`, `177K reduce`) than arithmetic. | **YES (`P0`)** — Execute built-in parametrized optimization task rollouts natively inside Rust with pre-generated deterministic noise arrays for exact parity. |
| **3** | `BehavioralProbe.probe` (`77` calls × `20` steps) | **`3.7%`** (`0.476 s` cum) | Interpreter + small vector checks | Three 5-step trajectories + origin stationarity + symmetric alignment executed in Python with string formatting & `np.round` per step. | **YES (`P1`)** — Fused native Rust `behavioral_probe_native` + V7 scale-invariance check. |
| **4** | `amde.v6` cold import latency | **`2,357 ms`** (`amde.v6.ir`/`benchmarks` chain) vs `28.7 ms` for `import amde` | Import graph / eager `sklearn` | `amde.v6.__init__` eagerly imports `benchmarks.py` which imports `sklearn.datasets`, `sklearn.model_selection`, `sklearn.preprocessing` at module load. | **YES (`P1`)** — `amde.v7.__init__` uses PEP 562 lazy `__getattr__` so startup stays `< 50 ms`. |
| **5** | `EGraph` (`canonicalize_ir_node`) | **`2.2%`** (`0.283 s` at `budget=30`, `344` calls; scales with `MotifLibrary`) | Pure-Python Union-Find & `itertools.product` | Python dict/tuple allocations inside `saturate()` + `extract()`. | **YES (`P2`)** — Flat arena Union-Find in `amde_egraph` + Rayon batch canonicalization. |
| **6** | `AMDEClassifier` (`budget=8s` fit on `breast_cancer`) | `4.472 s` total: `xgboost.get_config`/`update`, `posix.lstat`, `sklearn` | Already-native C++/C libraries + filesystem import scan | GBDT tree building and NumPy BLAS already execute in tuned C/C++ libraries. | **NO (Keep Python)** — Do not rewrite XGBoost/LightGBM/CatBoost/sklearn kernels into Rust. |

`tracemalloc` (`budget=12`, Python heap excluding NumPy C allocations): `peak = 0.07 MiB`, dominated by per-node `IRNode` dataclass construction and `backends.py` register list copies (`44,463` short-lived allocations in longer runs).

---

## 3. Baseline Execution Benchmark (`reference_ast` vs `pure_python` vs `compiled_numpy` vs `native_c`)

Measured with interleaved repetitions (warmup = 3 steps, `iters = 400 / 120 / 25`, Adam AlgIR triad) against a temporary `/tmp/amde_v6_c99_baseline/_algir_core.so` (`clang -O3 -std=c99 -shared -fPIC`):

| `dim` | `reference_ast` (med/p90 us) | `pure_python` (med/p90 us) | `compiled_numpy` (med/p90 us) | `native_c` C99 (med/p90 us) | Observation |
|---:|---:|---:|---:|---:|---|
| **10** | `153.5 / 175.0` | `48.1 / 51.3` | `60.5 / 67.1` | `44.8 / 62.4` | Per-step Python/ctypes marshaling consumes `~40 us`, dwarfing arithmetic (`< 0.1 us`). Fused rollout inside Rust removes this floor completely. |
| **64** | `156.4 / 180.9` | `168.3 / 191.0` | `60.8 / 65.4` | `46.0 / 64.2` | `pure_python` already degrades 3.6x vs `native_c`. |
| **512** | `181.3 / 205.4` | `1199.9 / 1357.9` | `75.7 / 81.1` | `58.8 / 77.2` | Scalar Python loops collapse by 20x. |
| **4096** | `276.1 / 334.2` | `9501.8 / 10066.2` | `144.0 / 165.8` | `142.7 / 168.3` | `native_c` parity with `compiled_numpy` via fused scratch buffers. |
| **65536** | `2360.5 / 2863.6` | `174972.7 / 189182.0` | `7645.8 / 10068.7` | `2838.6 / 3421.3` | `compiled_numpy` becomes 2.7x slower than C99 because temporary array allocations blow L2/L3 cache! |

---

## 4. Complete CUDA Dependency & Execution-Path Audit

Exhaustive scan across `src/amde/`, `pyproject.toml`, `setup.py`, and `.github/workflows/` identified **22** active files referencing CUDA, `torch_gpu`, MPS, or optional `torch`:

| Subsystem | Files | Current Usage / Behavior | V7 Action / Migration Status |
|---|---|---|---|
| **V7 Rust + Python (`amde.v7`, `rust/`)** | *(New in PR #21)* | Zero CUDA, zero `cudarc`, zero `torch.cuda`, zero `nvcc`, zero PTX | **Strictly CUDA-free** (enforced by AST + `Cargo.toml` + `cargo tree` CI tests). GPU via portable `wgpu` (Vulkan/DX12/Metal). |
| **V6 Adaptive Engine & Planner** | `src/amde/v6/backends.py`, `planner.py`, `hardware.py`, `src/amde/arena/runners/calibration.py` | V6 includes `torch_gpu` (`torch.cuda` / `mps`) backend activated at `dim >= 65536` | Preserved in V6 solely for V6 backward compatibility; **never imported or invoked by V7** (`amde.v7` routes large workloads to Rust SIMD/Rayon or `wgpu`). |
| **V5 Hardware & CLI (`amde`, `amde2`)** | `src/amde/cli.py`, `config.py`, `hardware/profile.py`, `evaluation/pipeline.py`, `orchestrator.py`, `runtime/amde2.py`, `runtime/resources.py` | Lazy `--device auto\|cpu\|cuda` CLI option + `nvidia-smi` / `torch.cuda` probe (falls back to CPU when absent) | Preserved in V5/CLI for V6 compatibility; untouched by V7. |
| **V5 PyTorch Tabular Trainer & Quantum** | `src/amde/models/trainer.py`, `torch_trainer.py`, `src/amde/quantum/{__init__,dynamic_circuits,kernel,maze,profiles,statevector,vqc}.py` | Optional `torch` extras (`v6-torch`, `quantum`) using CPU/optional CUDA | Preserved cleanly outside V7; optional `torch` is **not** a V7 dependency. |
| **Historical Docs & Arena** | `src/amde/arena/protocol.py`, `reports/*`, `docs/*` | Prose references documenting V6 hardware/CUDA rules | Preserved intact as historical record. |

---

## 5. Portable Non-CUDA Compute Evaluation (`wgpu` vs `cubecl` vs Rust CPU)

- **`wgpu` (`31.0.1` latest, pinned `24.0`–`31.x` verified with local Cargo):** Mature WebGPU implementation supporting Vulkan (Windows/Linux), DirectX 12 (Windows), and Metal (macOS) with zero CUDA runtime dependency. Confirmed physically enumerable on host Windows (`Intel UHD Graphics 630` Vulkan 1.3 + `NVIDIA Quadro P2000` Vulkan 1.4). Selected as ACR's V7 portable GPU backend (`gpu-wgpu` feature flag, cleanly optional via `--no-default-features`).
- **`cubecl` (`0.11.4` on crates.io):** Pre-1.0 research crate with heavy backend feature matrices (`wgpu`, `cuda`, `rocm`) and rapidly shifting APIs. Classified **`EXPERIMENTAL_DEFERRED`** in Phase 0 so PR #21 ships a clean, auditable, stable `wgpu` WGSL kernel without pre-1.0 proc-macro churn or accidental CUDA backend features.
- **CPU Backends:** Rust scalar + runtime-detected x86_64 AVX2/FMA intrinsics (`is_x86_feature_detected!`) + bounded `rayon` thread pools (`ThreadPoolBuilder`) guarantee zero-GPU machines (CI runners, laptops, headless Linux containers) get full native acceleration without illegal instruction traps (`-C target-cpu=native` is strictly forbidden).

---

## 6. Physical Hardware Limitations & Risk Register

1. **WSL2 vs Windows GPU Access:** WSL2 lacks a Vulkan hardware ICD for direct Linux `vulkaninfo`, whereas native Windows host exposes both Vulkan 1.3 (Intel UHD 630) and Vulkan 1.4 (Quadro P2000). **Mitigation:** ACR handles headless/zero-adapter Linux cleanly via CPU fallback and measures real physical GPUs natively on Windows via `acr_bench.exe`.
2. **Pascal GPU Hardware (`Quadro P2000`):** 4096 MiB VRAM, zero Tensor Cores, `f32` native compute shader execution (limited `f64` hardware throughput -> `f32` GPU dispatch requires explicit tolerance verification and dispatch only when `dim * batch` amortizes PCIe transfer).
3. **Python 3.14.4 Without `Python.h` on WSL2 Linux:** `/usr/include/python3.14` is absent. **Mitigation:** PyO3 `abi3-py310` feature + `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` builds ABI-stable native extensions cleanly with `maturin 1.16.0` without local Python development headers.
4. **Pure-Python Wheel Contract in `publish-pypi.yml`:** Existing `.github/workflows/publish-pypi.yml` builds a `py3-none-any` wheel using `AMDE_DISABLE_NATIVE_BUILD=1`. **Mitigation:** V7 adds a separate native `maturin` packaging pipeline (`rust/crates/amde_py/pyproject.toml` + `.github/workflows/v7-rust-acr.yml`) emitting honest platform-specific wheels (`manylinux`/`win_amd64`/`macosx`), while keeping V6 `AMDE_DISABLE_NATIVE_BUILD=1` pure-Python builds 100% functional.
