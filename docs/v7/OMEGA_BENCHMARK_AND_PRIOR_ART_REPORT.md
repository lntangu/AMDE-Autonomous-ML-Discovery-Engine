# AMDE V7 Omega — Benchmark & Prior-Art Landscape Report

**Artifact Provenance:** All quantitative measurements below are drawn verbatim from preserved JSON outputs in `reports/v7/`, `results/arena/official/`, and `research/v6/artifacts/`. Confirmatory OOD (`C1..C8`) was executed **once** (`reports/v7/omega_confirmatory_v1.json`) after all code and Omega track selections were frozen.

---

## 1. Prior-Art & Competitive Matrix (Measured vs Literature-Only)

AMDE explicitly distinguishes systems **measured directly in code** from external systems cited in literature (`PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`).

| System | Track / Domain | Evaluated Here? | Architecture / Mechanism | Empirical Standing & Caveats |
|---|---|---|---|---|
| **AutoGluon (`autogluon_tabular`)** | Tabular AutoML (Complete) | **YES** (Arena V2 Docker) | Multi-layer stack ensembling (`LightGBM`/`XGB`/`CatBoost`/NN) | **#1 Complete AutoML on Arena V2** (`mean_rank=1.5714`, `40/40` ok on 8 OpenML tasks, `20s` CPU limit vs `AMDEClassifier` `2.2857`, `30/40`, $p=0.1406$ `INCONCLUSIVE`). Stronger multi-modality tabular preprocessing & time management; lacks hash-chained `EventLedger`. |
| **FLAML (`flaml_automl`)** | Tabular AutoML (Complete) | **YES** (Arena V2 Docker) | Cost-Frugal Optimization (CFO) + BlendSearch | **#2 Complete AutoML on Arena V2** (`mean_rank=2.1429`, `40/40` ok, supports both classification & regression natively). Lighter weight than AutoGluon. |
| **Optuna (`Optuna_TPE_Parametric`)** | Parametric HPO / Optimizer Tuning | **YES** (`C1..C8` Protocol A/B) | TPE surrogate over fixed human-parameterized Adam/Lion/RMSProp template | **Strongest automated baseline on `C1..C8`**: `0.712690` (Protocol A, `60` evals) and `0.713285` (Protocol B, `2.0s`, `143.4` evals). Search space embeds strong human inductive bias rather than zero-prior arbitrary graphs. |
| **Random Search (`AlgIR`)** | Symbolic Zero-Prior Discovery | **YES** (`C1..C8` & Arena V2) | Uniform sampling of valid AST nodes + structural hash dedup | Confirmatory `C1..C8`: `0.670632` (Protocol A) / `0.602201` (Protocol B, `9.6` evals in Rust-free Python). Competitive at very low budgets (`budget=32` Arena V2 rank `2.25`). |
| **OpenEvolve / ShinkaEvolve** | LLM Code Evolution | **NO** (`NOT_INSTALLED`) | Open-source evolutionary code mutation via external LLM APIs | Require external LLM inference keys/endpoints excluded from offline reproducible CPU runs; arbitrary Python code synthesis rather than CUDA-free Rust VM rollouts. |
| **FunSearch** | LLM Combinatorial Search | **NO** (`PAPER_REFERENCE_ONLY`) | Island evolutionary program search with LLM priority functions | Frontier-LLM dependent; lacks offline zero-API algebraic E-Graph canonicalization. |
| **AlphaEvolve / AlphaDev** | Proprietary Frontier Discovery | **NO** (`PAPER_REFERENCE_ONLY`) | Multi-evaluator frontier-LLM evolutionary cascade (AlphaEvolve) / Assembly RL (AlphaDev) | Closed proprietary compute/LLM infrastructure; **never** claimed beaten or matched without direct execution. |

---

## 2. Polyglot & SIMD Kernels (`reports/v7/polyglot_and_scaling_benchmark.json`)

Measured on WSL2 Linux `x86_64` (`6` logical CPUs, AVX2+FMA supported; AVX-512F and ARM NEON `false`):

### 2.1 Zero-Copy FFI & Multi-ISA Single-Step Microbenchmark (`timings_us`, `max_abs_diff` vs scalar ref $\le 4.44 \times 10^{-16}$)

| Dimension (`dim`) | Pure Python | Compiled NumPy | C99 `ctypes` Zero-Copy | Rust Copy (`Vec`) | Rust Zero-Copy Scalar | Rust Zero-Copy SSE4.2 | Rust Zero-Copy AVX2+FMA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `49.20` | `160.10` | `81.60` | `3.80` | `1.50` | **`1.40`** | **`1.40`** |
| `128` | `695.95` | `58.95` | `44.20` | `16.55` | `7.40` | `5.20` | **`4.90`** |
| `2048` | `12803.50` | `207.20` | `191.95` | `100.10` | `184.45` | `121.35` | **`97.60`** |
| `16384` | — | `940.65` | **`843.25`** | `1599.80` | `1570.15` | `999.60` | `1018.55` |
| `65536` | — | `7657.30` | `3096.90` | `5788.00` | `3957.90` | `2917.80` | **`2681.20`** |

- At `dim=10` (low-dimensional per-step interpreter dominance), `rust_zerocopy_avx2_fma` cuts latency from `160.10 us` (`compiled_numpy`) and `81.60 us` (`c99_ctypes_zero_copy`) down to `1.40 us` (**114.4x** over NumPy).
- At `dim=16384`, both `c99_ctypes_zero_copy` (`843.25 us`) and `compiled_numpy` (`940.65 us`) beat Rust (`1018.55 us` AVX2+FMA, `999.60 us` SSE4.2).
- At `dim=65536`, `rust_zerocopy_avx2_fma` regains the lead at **`2681.20 us`**: **`2.856x`** faster than `compiled_numpy` (`7657.30 us`), **`2.159x`** faster than copying Rust (`5788.00 us`), **`1.476x`** faster than `rust_zerocopy_scalar` (`3957.90 us`), and **`1.155x`** faster than `c99_ctypes_zero_copy` (`3096.90 us`).
- **Numerical Reconciliation Note (`3.935x` vs `2.856x`):** Any summary referring to **`3.935x`** in [`reports/v7/polyglot_and_scaling_benchmark.json`](../../reports/v7/polyglot_and_scaling_benchmark.json) refers strictly to the **6-worker vs 1-worker Rayon multicore scaling ratio** (`215.482 ms` -> `54.765 ms`, `eval_speedup_vs_1t: 3.935` in Section 2.2 below), **not** to the single-step `dim=65536` zero-copy speedup vs NumPy (`2.856x`).
- **Polyglot Language Decisions:** C++17 prototype was left optional/unshipped (`compiled_with_clang: false`); Java/JNI was **REJECTED** (`javac_available_linux: false`; sub-millisecond vector stepping across JNI + JVM GC introduces copy/safepoint overhead without beating Rust/C99).

### 2.2 Multicore Scaling & Nested-Parallelism Caps (`32` programs × `6` tasks × `4` LRs)

`ThreadBudgetPolicy` sets `inner_threads = floor(6 / outer_workers)` across `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, and `RAYON_NUM_THREADS`:

| `workers` | `inner_threads` | Eval Time (`ms`) | Eval Speedup | Eval Parallel Eff. | Screen Time (`ms`) | Screen Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `6` | `215.482` | `1.000x` | `1.000` | `19.162` | `1.000x` |
| `2` | `3` | `89.576` | `2.406x` | `1.203` | `7.357` | `2.605x` |
| `3` | `2` | `89.862` | `2.398x` | `0.799` | `8.030` | `2.386x` |
| `4` | `1` | `81.187` | `2.654x` | `0.664` | **`6.326`** | **`3.029x`** |
| `6` | `1` | **`54.765`** | **`3.935x`** | `0.656` | `6.783` | `2.825x` |

---

## 3. Physical CUDA vs Portable (`wgpu` / OpenCL) & Concurrent CPU+GPU (`reports/v7/gpu_cuda_vs_portable_benchmark.json`)

Executed natively on Windows 11 host silicon (**NVIDIA Quadro P2000 5 GB**, **Intel UHD Graphics 630 iGPU**, `12`-thread AVX2+FMA CPU) on `f32` Adam `2,097,152`-element × `60`-step rollouts (`numpy_f32` CPU reference: `4858.571 ms`; `max_abs_diff <= 6.87e-5` across all GPUs):

| Backend | Hardware Device | H2D / Upload (`ms`) | Kernel Compute (`ms`) | D2H / Readback (`ms`) | Total E2E (`ms`) | Speedup vs NumPy |
|---|---|---:|---:|---:|---:|---:|
| `CUDA 12.6 NVRTC` | Quadro P2000 | `12.345` *(pageable)* | `12.803` | `11.953` | `40.498` | `120.0x` |
| `OpenCL` | Quadro P2000 | `8.347` | `5.162` | `6.898` | `21.724` | `223.7x` |
| `OpenCL` | Intel UHD 630 | `33.045` | `25.063` | `2.864` | `54.960` | `88.4x` |
| `wgpu` DX12 | Quadro P2000 | `19.771` | **`2.6658`** | `3.9355` | `26.3723` *(stand-alone)* / **`12.236`** *(sweep)* | `184.2x`–`397.1x` |
| `wgpu` DX12 | Intel UHD 630 | `19.5055` | `14.2558` | `3.7807` | `37.542` *(stand-alone)* | `129.4x` |

### Concurrent CPU + GPU Partitioning (`N = 2,097,152`, `steps = 60`, `amde_acr::benchmark_concurrent_cpu_gpu`)

- **Intel UHD Graphics 630 (`Vulkan`, `gpu_fraction=0.70`, 30% on Rayon AVX2+FMA):**  
  Single timed trial: `concurrent_wall = 32.348 ms` vs `cpu_only = 68.464 ms` (`2.116x`) and `gpu_only = 45.389 ms` (`1.403x` faster than GPU-only in that trial).
- **Intel UHD Graphics 630 (`Vulkan`, `gpu_fraction=0.85`):**  
  Single timed trial: `39.482 ms` vs `cpu_only = 68.231 ms` (`1.728x`) and `gpu_only = 50.973 ms` (`1.291x`).
- **Quadro P2000 (`Dx12`, `gpu_fraction=0.95`):**  
  Single timed trial: `11.670 ms` (`cpu_only = 66.947 ms`, `5.737x`) vs `gpu_only = 11.6525 ms` (**`0.9985x`**, i.e., `0.0175 ms` slower — **strict parity within single-trial timing noise, NOT a concurrency speedup**). At the sweep's `gpu_fraction=1.0` point on `Dx12`, `gpu_only_ms` measured `12.8928 ms` (`1.054x` vs `12.2364 ms`). Because the discrete P2000 computes 2M floats in `~2.67 ms`, host staging/readback transfer dominates.
- **Single-Trial & Uncertainty Caveat:** `run_concurrent_cpu_gpu` ([`rust/crates/amde_acr/src/lib.rs`](../../rust/crates/amde_acr/src/lib.rs)) executes **1 warmup + 1 single timed trial** per `(adapter, gpu_fraction)` point with no repeat count, standard deviation, or confidence interval. Across the 6 sweep points, `gpu_only_ms` itself varied from `11.0845 ms` to `12.8928 ms` on Quadro P2000 DX12 (`~16%` jitter) and from `45.0526 ms` to `62.3467 ms` on UHD 630 Vulkan (`0.50` concurrent even spiked to `109.9729 ms` = `0.423x`). Therefore, no statistically robust concurrency speedup is claimed on either GPU without future repeated multi-trial measurements and variance bounds.
- **Runtime vs Host CUDA Boundary:** AMDE's runtime (`amde.v7`, `amde_acr`) is strictly CUDA-free (`cuda_used = false`, zero CUDA crates or runtime imports); NVIDIA driver `582.78` and `CUDA 12.6 NVRTC` existed solely on the developer's Windows 11 workstation to run the standalone head-to-head comparison script. That `CUDA 12.6 NVRTC` baseline allocated default pageable host memory via `cuMemcpyHtoD`/`cuMemcpyDtoH` (`40.498 ms`) rather than pinned `cuMemAllocHost` + async streams; pinned DMA would reduce CUDA transfer time substantially.

---

## 4. Phase 4 Validation Ablation (`reports/v7/v7_tracks_ablation.json`)

Strictly `Discovery -> Validation` (`eval_budget = 40`, `5` seeds `[42, 101, 202, 303, 404]`, zero OOD/confirmatory access):

| Configuration | Val Mean | Val Median | Val Std | Median Time (`s`) | Track Notes |
|---|---:|---:|---:|---:|---|
| `V7_Baseline_ff4c195` | `0.589790` | `0.590922` | `0.028217` | `0.5152` | Frozen pre-Omega V7 baseline |
| `Track7.1_VoI` | **`0.619199`** | `0.590922` | `0.040610` | `0.5261` | Cost-aware VoI acquisition (`+0.0294` mean) |
| `Track7.2_SemanticFP` | `0.582803` | `0.590922` | `0.020193` | `0.5561` | Collision audit: `FP=0.0%` (`0/8`), `FN=0.0%` (`0/9`); LSH pruned `15` candidates -> disabled in `omega_default()` |
| `Track7.3_Adversarial` | `0.592364` | `0.590922` | `0.026111` | `0.5170` | Co-evolved `ADV_*` pool strictly isolated |
| `Track7.4_Compositional` | `0.600202` | `0.591906` | `0.044100` | `0.5492` | `18/60` verified motifs (`42` dead-dep rejected) |
| `V7_Omega_Combined` (`7.1+7.3+7.4`) | `0.594006` | **`0.600910`** | `0.058836` | `0.5633` | Higher median (`0.6009` vs `0.5909`) & lower variance than single tracks on median |
| `Track7.5_MetaTransfer_2Ep` | `0.590922` | `0.590922` | — | — | Validated `VALID_1_EPISODES` SHA-256 ledger transfer & weight update |

---

## 5. Single Pristine Phase 6 Confirmatory OOD Evaluation (`C1..C8`, `reports/v7/omega_confirmatory_v1.json`)

**Suite SHA-256:** `1c937f30a31fcd907d3067503df40a9a21b7bb0f134f9bee13a890ba3c4eccff` (`C1_smoothed_l1_lasso`, `C2_highdim_l2_logreg`, `C3_poisson_glm_count`, `C4_iris_mlp_3class`, `C5_linnerud_multioutput_mlp`, `C6_aniso_zakharov`, `C7_shifted_styblinski_tang`, `C8_noisy_lowrank_completion`). Executed **once** across `5` seeds `[11, 23, 37, 53, 71]`, `validation_top_k=3`, `workers=4`.

### 5.1 Protocol A — Matched Sample Budget (`eval_budget = 60`)

| Method | Time (`s`) | Evals/s | Mean Disc | Mean Val | Mean `C1..C8` | Std `C1..C8` | Median `C1..C8` | Nodes | Paired vs `V7_Omega` (`diff`, `p_raw`, `p_holm`, `Cliff δ`, `W/L/T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`V7_Omega`** *(zero-prior)* | `1.3748` | `49.824` | `0.601514` | `0.593741` | `0.691043` | `0.012644` | `0.693088` | `13.8` | *Reference* |
| `V7_Baseline_ff4c195` | `1.4076` | `50.141` | `0.662169` | `0.628309` | `0.683821` | `0.031027` | `0.690931` | `24.6` | `+0.007222`, `p=0.8125`, `p_holm=1.0`, `δ=+0.04` (`3/2/0`) |
| `AMDE_V6_Full` | `13.8976` | `4.372` | `0.568783` | `0.548605` | `0.640544` | `0.096961` | `0.702541` | `13.0` | `+0.050498`, `p=0.5000`, `p_holm=1.0`, `δ=-0.04` (`2/2/1`) |
| `Random` | `13.8792` | `4.399` | `0.594163` | `0.570982` | `0.670632` | `0.068524` | `0.705182` | `14.0` | `+0.020411`, `p=1.0000`, `p_holm=1.0`, `δ=-0.24` (`1/3/1`) |
| `RegEvo_LionStyle` | `17.3864` | `3.478` | `0.613407` | `0.557810` | `0.637310` | `0.083157` | `0.695921` | `27.2` | `+0.053733`, `p=0.5000`, `p_holm=1.0`, `δ=+0.12` (`2/3/0`) |
| `Optuna_TPE_Parametric` | `1.0985` | `59.184` | `0.730960` | `0.658582` | **`0.712690`** | `0.004987` | `0.714327` | `24.2` | `-0.021647`, `p=0.0625`, `p_holm=0.3125`, `δ=-1.00` (`0/5/0`) |

### 5.2 Protocol B — Matched Wall-Clock Compute Budget (`time_budget_s = 2.0`)

| Method | Mean Evals | Time (`s`) | Evals/s | Mean Disc | Mean Val | Mean `C1..C8` | Std `C1..C8` | Median `C1..C8` | Paired vs `V7_Omega_Compute` (`diff`, `p_raw`, `p_holm`, `Cliff δ`, `W/L/T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`V7_Omega_Compute`** | `495.0` | `2.0117` | `246.063` | `0.710816` | `0.659892` | `0.690549` | `0.046830` | `0.709077` | *Reference* (`49.39x` vs V6 throughput) |
| `V7_Baseline_Compute` | `527.2` | `2.0070` | **`262.709`** | `0.710797` | **`0.664453`** | `0.693974` | `0.024341` | `0.706884` | `-0.003426`, `p=0.9375`, `p_holm=1.0`, `δ=+0.20` (`3/2/0`) |
| `AMDE_V6_Full` | `10.6` | `2.1294` | `4.982` | `0.518618` | `0.480147` | `0.602201` | `0.120766` | `0.656405` | `+0.088348`, `p=0.3125`, `p_holm=1.0`, `δ=+0.60` (`4/1/0`) |
| `Random` | `9.6` | `2.0766` | `4.633` | `0.518618` | `0.480147` | `0.602201` | `0.120766` | `0.656405` | `+0.088348`, `p=0.3125`, `p_holm=1.0`, `δ=+0.60` (`4/1/0`) |
| `Optuna_TPE_Parametric` | `143.4` | `2.0068` | `71.456` | `0.735090` | `0.659405` | **`0.713285`** | `0.005468` | **`0.714327`** | `-0.022736`, `p=0.3750`, `p_holm=1.0`, `δ=-0.28` (`2/3/0`) |

*(Effect size column reports non-parametric Cliff's $\delta$; paired Cohen's $d$ is stored alongside `cliffs_delta` in `reports/v7/omega_confirmatory_v1.json`.)*

### 5.3 Human-Designed Reference Optimizers on `C1..C8`

`adam`: `0.721323` (`27` nodes), `adamw`: `0.720924` (`31` nodes), `rmsprop`: `0.715759` (`10` nodes), `sign_sgd`: `0.705182` (`4` nodes), `adagrad`: `0.699253` (`9` nodes), `nesterov`: `0.659519` (`11` nodes), `momentum`: `0.658693` (`7` nodes), `lion`: `0.681315` (`10` nodes), `sgd`: `0.548703` (`3` nodes).

### 5.4 Honest Scientific Interpretation

1. **Throughput leap is real (`49.39x` Protocol B, `~10.1x` Protocol A):** Rust zero-copy bytecode VM + AVX2/SSE4.2 + Rayon turns 2-second symbolic search from `10.6` evaluations (`AMDE_V6_Full`) into `495.0` evaluations (`V7_Omega_Compute`).
2. **Consistency & parsimony improved:** In Protocol A, `V7_Omega` had the highest mean `C1..C8` score among zero-prior symbolic searchers (`0.691043 ± 0.012644` with only `13.8` AST nodes vs V6 `0.640544 ± 0.096961` and V7 Baseline `0.683821 ± 0.031027`, `24.6` nodes).
3. **Zero statistical superiority claim against baselines at `n=5`:** All Holm-adjusted permutation p-values vs baselines are `>= 0.3125` (`INCONCLUSIVE_NO_SIGNIFICANT_DIFF`).
4. **`Optuna_TPE_Parametric` (`0.713`) and human `adam` (`0.721`) beat `V7_Omega` (`0.691`):** Parameterized tuning over known adaptive templates remains ahead of unconstrained zero-prior graph discovery at 60–500 evaluations. Closing this gap requires longer/richer multi-episode structural priors cleanly gated by Track 7.5's rollback ledger.
5. **Hardware & Track Caveats:** AVX-512F and ARM NEON codepaths exist behind compile/runtime guards (`#[target_feature(...)]` + runtime CPUID / `is_aarch64_feature_detected!`) but were NOT executed on physical AVX-512 or ARM silicon locally; Track 7.2 approximate LSH deduplication was disabled in `omega_default()` after hurting Validation mean (`0.5828` vs `0.5898`).

### 5.5 Scientific Forensic Reconciliation

- **Throughput Formula & Historical Comparison (`246.063` vs `4.982` vs `286.41 evals/s`):**
  - In `reports/v7/omega_confirmatory_v1.json` (Protocol B, `time_budget_s=2.0`, 5 seeds `[11, 23, 37, 53, 71]`, `workers=4`), `V7_Omega_Compute` executed `[514, 523, 459, 493, 486]` evals (mean **`495.0`**) in `[2.0057, 2.0165, 2.0143, 2.0168, 2.0051] s` (mean **`2.0117 s`**), giving `mean_evals_per_sec = 246.063`, vs `AMDE_V6_Full` at `4.982 evals/s` (`10.6` evals in `2.1294 s`) -> **`49.39x` evaluation-throughput multiplier**. That `49.39x` is an engineering execution-rate multiplier, **not** `49.39x` better discovery quality.
  - Historical **`286.41 evals/s`** (`reports/v7/discovery_benchmark_final.json`, Round 5, 2026-12-09, 10 seeds) measured pre-Omega `AMDE_V7_Compute` (`575.5` evals in `2.0093 s`) on the development-exposed `OOD1..OOD8` workflow. When re-evaluated in Phase 6 (`omega_confirmatory_v1.json`) on `C1..C8`, frozen pre-Omega `V7_Baseline_Compute` measured **`262.709 evals/s`** (`527.2` evals / `2.0070 s`), directly decomposing the gap vs `246.063` into ~`6.3%` Omega-track proposal/monitoring overhead (`262.7 -> 246.1`) and ~`8.3%` session/seed-subset variance (`286.4 -> 262.7`).
- **Warmup Equivalence & Seed Variance under Protocol B:** Because `AMDE_V6_Full` only completed `10–11` evaluations in `2.0 s`, it remained inside initial random warmup (`init_*` programs), producing identical Discovery (`0.518618`), Validation (`0.480147`), and `C1..C8` (`0.602201`) scores to `Random` (`9–10` evals) across all 5 seeds. On `V7_Omega_Compute`, seed `53` fell to `0.607598` (`C7=0.155404`, `C8=0.613743`), pulling mean (`0.690549`) slightly below `V7_Baseline_Compute` (`0.693974`), even though `V7_Omega_Compute` median (`0.709077`) slightly exceeded `V7_Baseline_Compute` (`0.706884`).
- **Statistical Power Floor (`n=5`):** With `n=5` paired seeds, the minimum possible two-sided exact sign-flip `p_raw` is $2/2^5 = 0.0625$; after Holm adjustment across 4–5 baselines, $p_{\text{holm}} < 0.05$ is mathematically unreachable ($p_{\text{holm}} \ge 0.25$ / `0.3125`), so **every paired confirmatory comparison is strictly `INCONCLUSIVE_NO_SIGNIFICANT_DIFF`**.
- **Suite Separation & SHA-256 Scope:** Development Rounds 1–5 exposed `OOD1..OOD8`; Phase 4 track selection used strictly `Discovery -> Validation`; Phase 6 `C1..C8` (`CONFIRMATORY_SUITE_SHA256 = 1c937f30a31fcd907d3067503df40a9a21b7bb0f134f9bee13a890ba3c4eccff`) ran once (`guard_opened_once: true`). **SHA-256 hashing verifies suite definition identity and task-ID disjointness; it does NOT cryptographically prove that holdout code/problems were never accessed out-of-band on a local developer machine.**
