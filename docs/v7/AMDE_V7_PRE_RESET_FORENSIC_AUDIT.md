# AMDE 7.0 — Pre-Reset Forensic Audit & Evidence-Based Architecture Plan

**Audit Date:** 2026-12-09  
**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`  
**Active Branch:** `research/amde-v7-rust-native-acr`  
**Verified Stable Base (`origin/release-amde-automl`):** `7a56eec699f39df98411dfa1992f1a80899d0e91` (PR #20 merged)  
**Immutable V6.0.0 Tag (`v6.0.0^{}`):** `1d983e171d9c0ae370c55b45e099750871221e23` (untouched)  
**Honest Status Disclosure:** Prior to the quota-conservation directive, work on `research/amde-v7-rust-native-acr` had already progressed through Phase 0 (`a704f54`), a 4-crate CUDA-free Rust prototype (`16e41a5`), Python `amde.v7` ACR/fallback + Windows physical GPU `acr_bench.exe` verification (`2a5f360`), Draft PR #21 creation, and uncommitted V7 discovery engine implementation (`src/amde/v7/discovery.py`). No full multi-seed V7 vs V6 confirmatory benchmark, full test suite, or release packaging has been executed yet.

---

## 1. Verified Git Baseline

| Ref / Artifact | Exact Verified State |
| :--- | :--- |
| `origin/release-amde-automl` | `7a56eec699f39df98411dfa1992f1a80899d0e91` (PR #20 merged) |
| `v6.0.0^{}` tag | `1d983e171d9c0ae370c55b45e099750871221e23` (immutable, untouched) |
| Active feature branch | `research/amde-v7-rust-native-acr` (3 commits ahead of `7a56eec`, latest commit `2a5f3600eca9b3e344ea29f7a317c2fc1e0a9450`) |
| Existing Draft PR | `https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/21` (Draft, unmerged; opened prior to pre-reset sprint; NOT modified during sprint) |
| `pyproject.toml` version | `6.0.0` (untouched; `amde.v7.__version__ = "7.0.0.dev0"`) |
| Historical evidence | `results/arena/official/*` and `research/v6/artifacts/*` untouched |

---

## 2. Current V6 Architecture

AMDE V6 separates two execution tracks:

1. **Tabular AutoML Track (V5/V6 `AMDEClassifier` / `AMDERegressor`):** Python orchestration over optimized C/C++ libraries (`xgboost`, `catboost`, `lightgbm`, `scikit-learn`, `scipy`, `numpy`). Profiling (`budget=8s` fit on `breast_cancer`, `4.472s`) confirms runtime is dominated by native C/C++ GBDT libraries and filesystem/module import checks—**NOT** Python algorithmic bottlenecks.
2. **Algorithm Discovery Track (V6 `SE_QDM_Engine`):**
   - `src/amde/v6/ir.py`: Typed AlgIR AST (`m_expr`, `v_expr`, `delta_expr`) with scalar/vector types and fail-closed `CandidateDivergenceError`.
   - `src/amde/v6/backends.py`: 5 execution backends: `reference_ast` (AST interpreter), `pure_python` (bytecode VM), `compiled_numpy` (vectorized bytecode), `native_c` (portable C99 `_algir_core.c` / `_algir_kernel.c` via CPython C-API or ctypes), and `torch_gpu` (optional `torch.cuda` / `mps`).
   - `src/amde/v6/planner.py` & `hardware.py` & `scheduler.py`: Adaptive backend selector (`dim <= 16 -> pure_python`, `16 < dim < 4096 -> native_c`, `dim >= 4096 -> compiled_numpy`, `dim >= 65536 -> torch_gpu` if CUDA/MPS available) + `ProcessPoolExecutor` + BLAS thread caps.
   - `src/amde/v6/egraph.py`: Pure-Python Union-Find E-Graph algebraic canonicalizer + `BehavioralProbe` (3 five-step trajectories + zero-grad stationarity + symmetric descent check).
   - `src/amde/v6/qd_archive.py` & `meta_policy.py`: 4D Behavioral MAP-Elites archive, Wake-Sleep `MotifLibrary`, `OnlineOperatorBandit`.
   - `setup.py` & `pyproject.toml`: `AMDE_DISABLE_NATIVE_BUILD=1` in `.github/workflows/publish-pypi.yml` ships a pure-Python `py3-none-any` wheel to PyPI—meaning PyPI users currently **do not receive `native_c`**.

---

## 3. Execution-Flow Diagram

```mermaid
flowchart TD
    subgraph V6["AMDE V6 Discovery Execution Flow (Per Candidate)"]
        E["SE_QDM_Engine (Python)"] --> EG["Python EGraph Union-Find (2.2%)"]
        EG --> PR["Python BehavioralProbe: 20 steps x 8 dim (3.7%)"]
        PR --> EV["evaluate_program_on_tasks: 6 tasks x 4 LRs x 60-80 steps"]
        EV -->|"~1,700 Python<->Backend crossings per eval"| VM["step_pure_python / native_c / compiled_numpy (65.1%)"]
        EV -->|"~1,700 Python task callbacks per eval"| TSK["Python closure lg(x, step, srng) on dim=8..12 (27.0%)"]
    end

    subgraph V7["AMDE V7 Fused Native + CUDA-Free ACR Flow"]
        V7E["AMDEV7DiscoveryEngine (Python Orchestrator + Surrogate)"] -->|"Batch / Single FFI"| REG["rust/amde_egraph (Flat Union-Find + SHA-256)"]
        V7E -->|"Single FFI call"| RPR["rust/amde_algir::behavioral_probe_native (+100x scale check)"]
        V7E -->|"1 FFI call = Full 24-rollout suite or Rayon batch"| RVM["rust/amde_algir (Fused Task Rollout + AVX2/FMA SIMD + Rayon)"]
        V7E -->|"Hardware-adaptive dispatch (cuda_used=false)"| ACR["rust/amde_acr (CPU SIMD/Rayon + wgpu Vulkan/DX12/Metal)"]
        V7E -.->|"Zero-native fallback"| PYFB["Pure-Python/NumPy fallback (exact schema parity)"]
    end
```

---

## 4. Ranked Performance Bottlenecks (`cProfile` + `tracemalloc`)

Measured on `SE_QDM_Engine(budget=30, seed=11, backend="pure_python")` (Python `3.14.4`, `12.944s` profiled across `13,910,509` calls; `tracemalloc` peak Python heap `0.07 MiB`):

| Rank | Component | Measured Share | Classification | Why It Is Slow | Recommendation |
|---:|---|---:|---|---|---|
| **1** | `step_program` -> `step_pure_python` / per-step FFI boundary | **65.1%** (`8.426s`, `44,463` step calls, `5.10M` `math.isfinite`) | Python interpreter + per-step boundary overhead | PyPI disables `native_c`; even with C99 `native_c`, `step_program` crosses Python↔C ~50,000 times per 30 evals (`~40 us/step` marshaling floor on `dim=10`). | **Port to Rust (Fused multi-step rollout)** — eliminates ~1,700 FFI crossings per eval. |
| **2** | Task objective closures `lg(x, step, srng)` (`dim=8..44`) | **27.0%** (`3.500s`, `720` rollouts, `195K` `np.asarray`) | Python callback + tiny-array NumPy dispatch overhead | NumPy ufunc dispatch on 8–12 element vectors costs orders of magnitude more than the arithmetic. | **Port built-in task suite rollouts into Rust** with deterministic pre-generated RNG arrays for exact parity. |
| **3** | `BehavioralProbe.probe` (`77` calls × `20` steps) | **3.7%** (`0.476s`) | Interpreter + string quantization | Runs 20 scalar/8-dim steps + `np.round` string formatting in Python per proposal; scales sharply under surrogate candidate pools (`K=12`). | **Port to Rust (`behavioral_probe_native`)** alongside 100x scale-invariance probe. |
| **4** | `import amde.v6` cold startup | **`2,357 ms`** vs `28.7 ms` (`import amde`) | Eager import chain | `amde.v6.__init__` eagerly imports `benchmarks.py` -> `scikit-learn`. | **Fix in Python via PEP 562 lazy `__getattr__`** (measured `import amde.v7`: `73.7–86.9 ms`). |
| **5** | `EGraph` (`canonicalize_ir_node`) | **2.2%** (`0.283s` at `budget=30`) | Pure-Python Union-Find / tuple allocations | Scales with Wake-Sleep `MotifLibrary` and candidate pool screening (`12x` more calls in V7). | **Port to Rust (`amde_egraph`)** with flat Union-Find + Rayon batch canonicalization. |
| **6** | Tabular AutoML (`AMDEClassifier` fit) | `4.472s` (`budget=8s`) | Already-native C/C++ ML libraries | Dominated by `xgboost` / `sklearn` C/C++ kernels. | **Do NOT rewrite in Rust.** Keep Python integration. |

---

## 5. Python / NumPy / C99 / Rust Comparison (Measured)

Interleaved single-step benchmark (`Adam` AlgIR triad, Linux WSL2 Intel Core i7-8850H AVX2+FMA; `native_c` compiled with `clang -O3 -std=c99 -shared -fPIC`; `rust_algir_step_raw` via PyO3 `abi3-py310` `tobytes()`):

| `dim` | `reference_ast` (med us) | `pure_python` (med us) | `compiled_numpy` (med us) | `native_c` C99 (med us) | `rust_step_raw` (med us) | Finding |
|---:|---:|---:|---:|---:|---:|---|
| **10** | `153.5` | `48.1` | `60.5` | `44.8` | **`4.2`** (`11.5x` vs Py/NP) | Rust PyO3 beats C99 ctypes by ~10x at small `dim`, but fused multi-step rollout removes even the `4 us` boundary. |
| **64** | `156.4` | `168.3` | `60.8` | `46.0` | **`6.8`** (`9.2x` vs NP) | Scalar Python degrades sharply; Rust raw-buffer kernel dominates. |
| **512** | `181.3` | `1,199.9` | `75.7` | `58.8` | **`30.6`** (`2.5x` vs NP) | Rust still wins, though `tobytes()` copy overhead grows linearly with `dim`. |
| **4,096** | `276.1` | `9,501.8` | **`144.0`** | **`142.7`** | `222.0` (`0.66x` vs NP) | **Critical finding:** Single-step `tobytes()` Rust FFI loses to NumPy at `dim >= 2048`. ACR routes single-step `dim >= 2048` back to `compiled_numpy` unless using fused multi-step execution. |
| **65,536** | `2,360.5` | `174,972.7` | `7,645.8` (or `1,476` warm) | `2,838.6` | `6,248.4` (`tobytes` copy-bound) | Single-step copying loses; multi-step fused CPU SIMD or GPU (`wgpu`) amortizes transfer. |

**End-to-end fused discovery smoke (newly measured):** `AMDE_V7` (`eval_budget=10`, `seed=11`, Rust fused rollout) completed **10 full 24-rollout Discovery evaluations in `0.1013s` (`98.68 evals/sec`)**, compared to V6's `12.944s` profiled / multi-second unprofiled Python loop.

---

## 6. CUDA Dependency Inventory

Exhaustive repository scan (`src/amde/`, `pyproject.toml`, `setup.py`, `.github/workflows/`) found **22 active files** referencing CUDA / `torch_gpu` / MPS / optional `torch`:

| Classification | Files | Behavior | Non-CUDA V7 Replacement |
|---|---|---|---|
| **Optional runtime capability (V6 AlgIR)** | `src/amde/v6/backends.py`, `planner.py`, `hardware.py`, `src/amde/arena/runners/calibration.py` | Optional `torch_gpu` (`torch.cuda` / `mps`) selected only at `dim >= 65536` when PyTorch GPU is present; falls back to CPU. | Preserved untouched for V6 backward compatibility; **never imported by V7**. V7 uses `amde_acr` (Rust AVX2/FMA + Rayon + `wgpu` Vulkan/DX12/Metal). |
| **Optional runtime capability (V5 CLI/HW)** | `src/amde/cli.py`, `config.py`, `hardware/profile.py`, `evaluation/pipeline.py`, `orchestrator.py`, `runtime/amde2.py`, `runtime/resources.py` | Optional `--device auto\|cpu\|cuda` + `nvidia-smi`/`torch.cuda` probe with CPU fallback. | Untouched in V5/V6 for backward compatibility; zero V7 dependency. |
| **Optional runtime capability (V5 Torch/Quantum)** | `src/amde/models/trainer.py`, `torch_trainer.py`, `src/amde/quantum/*.py` (7 files) | Optional extras (`v6-torch`, `quantum`). | Excluded from V7 core. |
| **Historical documentation / Arena specs** | `src/amde/arena/protocol.py`, `docs/*`, `reports/*` | Prose / schema descriptions of V6 hardware tiers. | Preserved as immutable historical evidence. |
| **Active production V7 (`rust/`, `src/amde/v7/`)** | `rust/crates/*`, `src/amde/v7/*` | **ZERO CUDA** (`cargo tree` confirmed zero `cuda`/`nvcc`/`cudnn`/`cublas`/`ptx` crates; `cuda_used: false`). | Native CUDA-free design from day one. |

---

## 7. Recommended CUDA-Free ACR Architecture (`amde_acr`)

| Backend Tier | Implementation | Hardware Coverage | Measured Host Verification | Dispatch Rule |
|---|---|---|---|---|
| **Tier 1: Rust CPU Scalar + Runtime SIMD** | `amde_algir` scalar + `is_x86_feature_detected!("avx2")` / `fma` (NO `-C target-cpu=native`) | 100% x86_64/arm64 laptops, servers, CI runners | Verified on WSL2 Linux + Windows (Intel i7-8850H); exact `<1e-10` parity on smooth tasks | Default for fused task suites, probes, and single-step `dim < 2048`. |
| **Tier 2: Bounded Rayon Parallelism** | `rayon::ThreadPoolBuilder` (`workers <= physical/budget cap`) | Multi-core CPUs | Integrated in `native_eval_batch` & `egraph_canonicalize_batch` | Used for `batch_size >= 2` (compute-budget batches & Validation selection). |
| **Tier 3: NumPy Vectorized Crossover** | `compiled_numpy` | Universal | Measured `144 us` vs Rust single-step `222 us` at `dim = 4096` | Single-step non-fused calls with `dim >= 2048`. |
| **Tier 4: Portable GPU via `wgpu` (`24.0.5`, optional `gpu-wgpu` feature)** | WGSL compute shaders over Vulkan / DX12 / Metal; strictly filters out software adapters (`"Cpu"` / `llvmpipe` / `Microsoft Basic Render Driver`) | NVIDIA, AMD, Intel integrated/discrete GPUs on Windows, Linux, macOS—**zero CUDA** | **Verified on physical Windows GPUs (`reports/v7/windows_physical_gpu_acr_bench.json`, `cuda_used=false`, 2M elems × 60 steps incl. upload+readback):** Quadro P2000 DX12 `24.85ms` vs CPU `3354.58ms` (**135.01x**), Quadro P2000 Vulkan `32.26ms` (**104.78x**), Intel UHD 630 DX12 `37.71ms` (**89.75x**), Intel UHD 630 Vulkan `46.47ms` (**73.58x**), max f32 diff `<= 6.68e-6`. | Activated ONLY when `elements >= 262,144`, `require_f64_strict == false`, and a physical `DiscreteGpu`/`IntegratedGpu` exists. |
| **Deferred / Rejected** | `cubecl` (`0.11.4`), OpenCL | Pre-1.0 API churn (`cubecl` pulls heavy CUDA/ROCm feature trees); OpenCL deprecated on macOS & weak driver parity | Audited in Phase 0 | Deferred; revisit only if custom matmul/tensor-core kernels become a profiled bottleneck. |

---

## 8. Rust Migration Priorities

| Priority | Vertical Slice | Expected End-to-End Impact | Bottleneck Confidence | Complexity / Risk | Status |
|---:|---|---|---|---|---|
| **P0 (First Slice)** | **Fused multi-step task suite rollout + AlgIR scalar/AVX2 VM + Rayon batch (`amde_algir`)** | **Very High (10x–40x+ eval throughput)** — attacks 92.1% (`65.1% + 27.0%`) of Discovery wall time | **High** (`cProfile` measured) | Medium; strict parity required across all 11 built-in task families | **Implemented & parity-tested** (`adam`/`sgd`/`momentum`/`nesterov`/`adagrad` exact `<1e-10`; `OOD4_digits_mlp` exact through step 20, 1-sample argmax sensitivity at step 100 under `rmsprop`). |
| **P1** | **Fused `BehavioralProbe` + 100x scale-invariance probe (`amde_algir`)** | **High under V7 candidate pools** (`12x` proposal screening) | **High** | Low; exact Python float signature parity required | **Implemented & hash-parity verified.** |
| **P1** | **Lazy `amde.v7` import + ACR hardware dispatcher (`amde_acr`, `amde.v7.runtime`)** | Cuts cold import `2,357ms -> 74–87ms`; enables CUDA-free GPU offload | **High** | Low–Medium (must filter software `llvmpipe`/WARP adapters) | **Implemented & verified on Windows GPUs.** |
| **P2** | **Flat Union-Find `EGraph` (`amde_egraph`)** | Eliminates Python dict/tuple churn during pool screening & Wake-Sleep | **Medium–High** | Medium | **Implemented & hash-parity verified.** |
| **Do NOT Port** | Tabular AutoML estimators (`xgboost`, `catboost`, `lightgbm`, `sklearn`) | **Negative ROI** — already native C/C++ | **High** | Very High maintenance cost | **Explicitly kept in Python.** |

---

## 9. Discovery-Quality Weaknesses in AMDE V6

1. **No Acquisition Surrogate (Blind Post-Probe Evaluation):** Every proposal passing E-Graph + BehavioralProbe immediately consumes a full 24-rollout Discovery evaluation, wasting budget on structurally valid but low-potential candidates.
2. **Missing Extreme Gradient-Scale Filter:** V6's probe covers gradients up to `20.0`, allowing unnormalized polynomial rules that explode on high-condition-number OOD tasks (`OOD1_highdim_quad` $\kappa=5000$, `OOD4_digits_mlp`) to waste full Discovery evaluations.
3. **Single-LR / Arithmetic-Mean Selection Overfitting:** Selecting archive elites and Validation winners solely on `max_lr mean(task_scores)` rewards brittle single-LR spikes that fail on worst-case OOD families.
4. **Conflation of Evaluation Count vs Wall-Clock Compute:** V6's sequential Python loop cannot exploit multi-core batching or multi-fidelity screening without breaking 1-to-1 evaluation-count fairness.

---

## 10. Prior-Art Research Summary

- **LLM-Guided Program Discovery (`AlphaEvolve`, `FunSearch`, `OpenEvolve`, `ShinkaEvolve`):** Combine evolutionary/island archives with LLM code diffs and multi-stage evaluators. High capability on open-ended code, but dependent on external proprietary/hosted LLMs, high API cost, and non-deterministic generation; lack algebraic E-Graph equivalence reduction.
- **Symbolic & Zero-Prior Optimizer Discovery (`AutoML-Zero`, `Lion` / Regularized Evolution):** Prove compact symbolic update rules (like Lion) can be discovered without LLMs, using functional hash deduplication and aging evolution, but suffer high sample complexity without behavioral surrogates or stability-aware selection.
- **Quality-Diversity (`MAP-Elites`) & Bayesian/Surrogate Search (`Optuna` TPE/CMA-ES, GP-UCB):** MAP-Elites preserves stepping stones across niches, while surrogate models (`UCB` / `EI`) focus expensive evaluations on high-value or high-uncertainty regions. Combining MAP-Elites proposal generation with cheap **behavioral-feature UCB pre-screening** bridges both worlds at zero external API cost.
- **Multi-Fidelity & Tabular AutoML (`Hyperband/ASHA`, `FLAML` CFO, `AutoGluon`):** ASHA/CFO maximize discovery productivity per wall-clock second by terminating poor candidates early—valid strictly under a **compute-budget protocol**, never disguised as matched full-evaluation counts.
- **Learned Optimizers (`VeLO` / L2O):** Strong in-distribution adaptation via neural meta-training, but opaque, non-symbolic, and prone to OOD drift.

---

## 11. Proposed V7 Research Architecture (`src/amde/v7/discovery.py`)

Four orthogonal, independently toggleable scientific mechanisms (preserving V6's zero-prior fairness—no seeded Adam/Lion):

1. **Zero-Cost 100x Scale-Invariance Probe (`use_scale_invariance_probe=True`):** 2-step `100x * sym_grad` probe at `lr=0.1` inside Rust rejects exploding rules at zero task-eval cost and outputs continuous `scale_stability` $\in (0, 1]$.
2. **Pool-Based Behavioral UCB Surrogate (`use_surrogate_pool=True`, `K=12`):** Generates `K=12` unique E-Graph+probe-valid proposals per step, embeds each into a deterministic 16-D vector (4D descriptor + `scale_stability` + 3 AST sizes + 8 op-family frequencies), and selects via closed-form L2 Ridge regression ($\alpha=1.0$) + standardized 5-NN distance UCB ($\beta=0.35$).
3. **Stability-Regularized Selection Objective (`use_stability_regularization=True`):** Computed at zero extra eval cost from `per_task` and `per_lr_scores`:
   $$S_{\text{stab}} = 0.65 \cdot F_{\text{raw}} + 0.20 \cdot \text{CVaR}_{25\%} + 0.15 \cdot (F_{\text{raw}} \cdot R_{\text{LR}}) - 0.002 \cdot C_{\text{norm}}$$
   Raw V6 fitness $F_{\text{raw}}$ is ALWAYS retained unchanged for apples-to-apples reporting.
4. **Strict Protocol Separation:**
   - `eval_budget`: Matched full-suite evaluation count; ASHA disabled.
   - `compute_budget`: Matched wall-clock seconds (`time_budget_s`); Rust Rayon batches (`native_eval_batch`) + optional 2-rung ASHA screening (`max_steps_override=25` -> top-25% promoted).

---

## 12. V6 Benchmark Reproduction Commands

Existing valid V6 / Arena evidence in repo: `research/v6/artifacts/*`, `results/arena/official/*` (V1, V2, V2.1 immutable bundles). Exact reproduction commands:

```bash
# 1. Verify existing Arena official V2/V2.1 bundle integrity (read-only)
python3 -m amde.arena verify results/arena/official/official_discovery_sample_qual_v2
python3 -m amde.arena verify results/arena/official/official_discovery_compute_qual_v2

# 2. Reproduce V6 single-seed discovery + baseline comparison (low-cost check)
python3 -c "from amde.v6.engine import SE_QDM_Engine; from amde.v6.benchmarks import build_discovery_tasks; print(SE_QDM_Engine().discover(build_discovery_tasks(), budget=30, seed=11)['best_fitness'])"

# 3. Reproduce V6 vs V7 native parity smoke
python3 -m amde.v7 info --json
python3 -m amde.v7 discover --protocol eval_budget --eval-budget 10 --seed 11 --json
```

---

## 13. Proposed V7 vs V6 Confirmatory Comparison Protocol

**Primary Discovery-Productivity Metrics (pre-registered before confirmatory runs):**

1. **Compute-Budget Productivity (Primary Efficiency Metric):** Raw V6 Sealed OOD fitness achieved under strictly matched wall-clock compute budget (`time_budget_s = 2.0s` and `10.0s`, identical CPU core/thread cap, 5–10 seeds), plus throughput (`valid_full_evals / second`) and **time-to-target-OOD-fitness** speedup factor ($\text{TTQ}_{V6} / \text{TTQ}_{V7}$ — directly testing the 3–5x target!).
2. **Evaluation-Budget Sample Efficiency (Primary Algorithmic Metric):** Raw V6 Sealed OOD fitness at strictly matched `eval_budget = 60` across **10 seeds** (`[11, 23, 37, 53, 71, 89, 101, 127, 149, 173]`), comparing `AMDE_V7` against `AMDE_V6_Full`, `Random`, `StandardGP`, `RegEvo_LionStyle`, and the 6 human optimizers (`sgd`, `momentum`, `nesterov`, `sign_sgd`, `adagrad`, `rmsprop`, `adam`).
3. **Statistical Rigor:** Exact paired sign-flip permutation tests ($2^{10}=1024$ exact permutations), Holm-Bonferroni correction across confirmatory comparisons, 95% bootstrap CIs, Win/Loss/Tie, paired Cohen's $d$, and explicit `INCONCLUSIVE / NO_SIGNIFICANT_GAIN` verdicts whenever Holm $p \ge 0.05$.
4. **Zero-Leakage Rule:** `SealedOODSuite` is instantiated fresh per seed and opened strictly once after Validation selection.

---

## 14. Hardware Compatibility Risks

1. **WSL2 lacks hardware Vulkan ICD:** Linux inside WSL2 only sees Mesa `llvmpipe` (`device_type: "Cpu"`). Mitigated by strict `DiscreteGpu | IntegratedGpu` filtering in `amde_acr::dispatch()`.
2. **Pascal GPU (`Quadro P2000`) f64 limitations:** Consumer/Pascal GPUs have slow hardware `f64` and DX12 reports `f64_shader_supported: false`. Mitigated by `require_f64_strict` defaulting to `true` (CPU SIMD f64) and explicit `f32` tolerance documentation (`<= 6.68e-6`) for large `wgpu` offload.
3. **Missing `Python.h` on Python 3.14 Linux & Windows MSVC absence:** Mitigated via PyO3 `abi3-py310` + `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` on Linux and `x86_64-pc-windows-gnu` (MSYS2 UCRT64 GCC) locally, plus GitHub Actions `ubuntu-latest` / `windows-latest` / `macos-latest` native wheel builds.
4. **PyPI `py3-none-any` contract in `publish-pypi.yml`:** Existing `AMDE_DISABLE_NATIVE_BUILD=1` pure-Python build must remain 100% intact; native Rust wheels ship via separate `maturin` pipeline (`amde-v7-native`) with seamless Python fallback when absent.

---

## 15. Open Technical Questions

1. Does V7's behavioral UCB surrogate + stability-regularized objective achieve statistically significant Sealed OOD gains over V6 at matched `eval_budget=60` across 10 seeds, or do most gains come from compute-budget throughput (`98+ evals/s` vs Python)?
2. Does 2-rung ASHA (`asha_rung1_steps=25`) bias against slow-warmup adaptive optimizers (e.g., momentum/Adam variants) on Validation/Sealed OOD? Needs an ablation (`use_asha_screening=True` vs `False`) under matched `compute_budget`.
3. Can `amde_algir`'s single-step Python API switch from `tobytes()` to Python Buffer Protocol / zero-copy NumPy `PyReadonlyArray1` (`rust-numpy`) to push the single-step crossover above `dim = 2048`?
4. How does AMDE V7's discovered optimizer quality compare against external open-source evolutionary/AutoML baselines (Optuna, OpenEvolve/ShinkaEvolve where authorized) on the Arena V2.1 benchmark suite?

---

## 16. Explicit Unverified Assumptions

- **NOT YET VERIFIED:** Whether `AMDE_V7` beats `AMDE_V6_Full`, `StandardGP`, or `RegEvo_LionStyle` with statistical significance on 10-seed Sealed OOD (`eval_budget=60`) or 5-seed `compute_budget=2.0s` (confirmatory script `scripts/v7/run_v7_benchmarks.py` has NOT been written or executed yet).
- **NOT YET VERIFIED:** Exact 3–5x **quality-adjusted** discovery productivity (time-to-target OOD score) on multi-seed runs; only raw execution throughput (`98.68 evals/s` on a single 10-eval smoke) and GPU microbenchmark (`73.6x–135.0x` at 2M elements) have been measured so far.
- **NOT YET VERIFIED:** Native Rust wheel compilation and parity on macOS Metal (`macos-latest`) and Windows PyO3 `.pyd` wheel (only Windows standalone `acr_bench.exe` and Linux `cp310-abi3` wheel have been built/tested; Windows Python fallback tests have not yet been run).
- **NOT YET VERIFIED:** Full repository CI matrix, V6 regression tests, and `SHA256SUMS.txt` manifest update after V7 additions.
