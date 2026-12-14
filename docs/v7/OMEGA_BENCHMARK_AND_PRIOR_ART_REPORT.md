# AMDE V7 Omega — Benchmark & Prior-Art Landscape Report

**Artifact Provenance:** Quantitative measurements below are drawn verbatim from preserved JSON outputs in `reports/v7/`, `results/arena/official/`, and `research/v6/artifacts/`. Historical V7 Alpha confirmatory OOD (`reports/v7/omega_confirmatory_v1.json`, WSL2 Linux) is **preserved untouched as superseded historical evidence** after V7.1 forensic audit F-01 identified unfrozen human-baseline LR selection on `C1..C8`; current validation-frozen confirmatory evidence for **AMDE V7.1 (`7.1.0`)** is `reports/v7/omega_confirmatory_v2_frozen_lr.json`.

---

## 1. Prior-Art & Competitive Matrix (Measured vs Literature-Only)

AMDE explicitly distinguishes systems **measured directly in code** from external systems cited in literature (`PAPER_REFERENCE_ONLY` or `NOT_INSTALLED`).

| System | Track / Domain | Evaluated Here? | Architecture / Mechanism | Empirical Standing & Caveats |
|---|---|---|---|---|
| **AutoGluon (`autogluon_tabular`)** | Tabular AutoML (Complete) | **YES** (Arena V2 Docker) | Multi-layer stack ensembling (`LightGBM`/`XGB`/`CatBoost`/NN) | **#1 Complete AutoML on Arena V2** (`mean_rank=1.5714`, `40/40` ok on 8 OpenML tasks, `20s` CPU limit vs `AMDEClassifier` `2.2857`, `30/40`, $p=0.1406$ `INCONCLUSIVE`). Stronger multi-modality tabular preprocessing & time management; lacks hash-chained `EventLedger`. |
| **FLAML (`flaml_automl`)** | Tabular AutoML (Complete) | **YES** (Arena V2 Docker) | Cost-Frugal Optimization (CFO) + BlendSearch | **#2 Complete AutoML on Arena V2** (`mean_rank=2.1429`, `40/40` ok, supports both classification & regression natively). Lighter weight than AutoGluon. |
| **Optuna (`Optuna_TPE_Parametric`)** | Parametric HPO / Optimizer Tuning | **YES** (`C1..C8` Protocol A/B, `v2_frozen_lr`) | TPE surrogate over fixed human-parameterized Adam/Lion/RMSProp template | **Strongest automated baseline on `C1..C8`**: `0.700826` (Protocol A, `60` evals) and `0.701450` (Protocol B, `2.0s`, `162` evals; superseded historical `v1`: `0.712690` / `0.713285`). Search space embeds strong human inductive bias rather than zero-prior arbitrary graphs. |
| **Random Search (`AlgIR`)** | Symbolic Zero-Prior Discovery | **YES** (`C1..C8` & Arena V2) | Uniform sampling of valid AST nodes + structural hash dedup | Confirmatory `C1..C8` (`v2_frozen_lr`): `0.600861` (Protocol A) / `0.566384` (Protocol B, `10.2` evals in pure-Python fallback). Competitive at very low budgets (`budget=32` Arena V2 rank `2.25`). |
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

## 5. Validation-Frozen Confirmatory OOD Evaluation (`C1..C8`, `reports/v7/omega_confirmatory_v2_frozen_lr.json`)

> **Supersession Notice (V7.1 Finding F-01):** Earlier V7 Alpha confirmatory bundle [`reports/v7/omega_confirmatory_v1.json`](../../reports/v7/omega_confirmatory_v1.json) evaluated human reference baselines via `native_eval_task_suite(bprog, conf_tasks, use_simd=True)` without freezing validation `best_lr` (`fixed_lr`), inflating `nesterov` (`+0.252323`), `momentum` (`+0.112392`), `sign_sgd` (`+0.078780`), and `rmsprop` (`+0.033219`). `omega_confirmatory_v1.json` is preserved untouched as superseded historical evidence and replaced here by `omega_confirmatory_v2_frozen_lr.json` (`amde-v7-native==7.1.0` active on Windows 11 x86_64, Python 3.14), where **every method and all 9 human baselines** evaluate `C1..C8` strictly at their validation-frozen `fixed_lr`.

**Suite SHA-256:** `1c937f30a31fcd907d3067503df40a9a21b7bb0f134f9bee13a890ba3c4eccff` (`C1_smoothed_l1_lasso`, `C2_highdim_l2_logreg`, `C3_poisson_glm_count`, `C4_iris_mlp_3class`, `C5_linnerud_multioutput_mlp`, `C6_aniso_zakharov`, `C7_shifted_styblinski_tang`, `C8_noisy_lowrank_completion`). Executed across `5` seeds `[11, 23, 37, 53, 71]`, `validation_top_k=3`, `workers=4`, `native_rust_available=true`, `cuda_used=false`.

### 5.1 Protocol A — Matched Sample Budget (`eval_budget = 60`, `v2_frozen_lr`)

| Method | Time (`s`) | Evals/s | Mean Disc | Mean Val | Mean `C1..C8` | Std `C1..C8` | Median `C1..C8` | Nodes | Paired vs `V7_Omega` (`diff`, `p_raw`, `p_holm`, `Cliff δ`, `W/L/T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`V7_Omega`** *(zero-prior)* | `0.9517` | `63.082` | `0.605828` | `0.601719` | `0.613289` | `0.067930` | `0.616803` | `14.2` | *Reference* |
| `V7_Baseline_ff4c195` | `0.9704` | `62.046` | `0.630845` | `0.616382` | `0.647722` | `0.071005` | `0.650879` | `26.6` | `-0.034434`, `p=0.6250`, `p_holm=1.0`, `δ=-0.36` (`2/3/0`) |
| `AMDE_V6_Full` | `12.6465` | `4.862` | `0.598800` | `0.576022` | `0.579633` | `0.119601` | `0.622138` | `17.4` | `+0.033655`, `p=0.7500`, `p_holm=1.0`, `δ=+0.04` (`3/2/0`) |
| `Random` | `12.3022` | `4.887` | `0.594163` | `0.570982` | `0.600861` | `0.036318` | `0.626402` | `14.0` | `+0.012427`, `p=0.8125`, `p_holm=1.0`, `δ=+0.04` (`3/2/0`) |
| `RegEvo_LionStyle` | `15.4988` | `3.883` | `0.614424` | `0.557810` | `0.619220` | `0.070183` | `0.637404` | `27.2` | `-0.005931`, `p=0.9375`, `p_holm=1.0`, `δ=-0.12` (`2/3/0`) |
| `Optuna_TPE_Parametric` | `0.7174` | `84.572` | `0.730960` | `0.658582` | **`0.700826`** | `0.009610` | **`0.699665`** | `24.2` | `-0.087538`, `p=0.1250`, `p_holm=0.625`, `δ=-0.68` (`1/4/0`) |

### 5.2 Protocol B — Matched Wall-Clock Compute Budget (`time_budget_s = 2.0`, `v2_frozen_lr`)

| Method | Mean Evals | Time (`s`) | Evals/s | Mean Disc | Mean Val | Mean `C1..C8` | Std `C1..C8` | Median `C1..C8` | Paired vs `V7_Omega_Compute` (`diff`, `p_raw`, `p_holm`, `Cliff δ`, `W/L/T`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`V7_Omega_Compute`** | `493.0` | `2.0076` | `245.556` | `0.711274` | `0.649310` | `0.690861` | `0.037107` | **`0.711933`** | *Reference* (`45.42x` vs V6 throughput) |
| `V7_Baseline_Compute` | `517.0` | `2.0099` | **`257.235`** | `0.699519` | `0.647745` | `0.687521` | `0.013146` | `0.685155` | `+0.003340`, `p=0.8125`, `p_holm=1.0`, `δ=+0.20` (`3/2/0`) |
| `AMDE_V6_Full` | `11.2` | `2.0701` | `5.406` | `0.562056` | `0.507108` | `0.613140` | `0.076669` | `0.626402` | `+0.077722`, `p=0.1875`, `p_holm=0.5625`, `δ=+0.84` (`4/1/0`) |
| `Random` | `10.2` | `2.0722` | `4.920` | `0.518618` | `0.480147` | `0.566384` | `0.086623` | `0.626402` | `+0.124477`, `p=0.0625`, `p_holm=0.25`, `δ=+1.00` (`5/0/0`) |
| `Optuna_TPE_Parametric` | `162.0` | `2.0088` | `80.644` | `0.735968` | `0.660947` | **`0.701450`** | `0.010822` | `0.704438` | `-0.010589`, `p=0.5000`, `p_holm=1.0`, `δ=+0.12` (`3/2/0`) |

*(Effect size column reports non-parametric Cliff's $\delta$; paired Cohen's $d$ and 95% confidence intervals are stored verbatim in `reports/v7/omega_confirmatory_v2_frozen_lr.json`.)*

### 5.3 Human-Designed Reference Optimizers on `C1..C8` (Validation-Frozen LR vs Superseded Unfrozen `v1`)

| Baseline | Validation `best_lr` (`fixed_lr`) | Confirmatory `best_lr` | `v2_frozen_lr` `C1..C8` | Superseded `v1` (Unfrozen) | Delta (`v2 - v1`) | Nodes |
|---|---:|---:|---:|---:|---:|---:|
| `adam` | `0.1` | `0.1` | **`0.721323`** | `0.721323` | `0.000000` | `27` |
| `adamw` | `0.1` | `0.1` | `0.720924` | `0.720924` | `0.000000` | `31` |
| `adagrad` | `0.1` | `0.1` | `0.699253` | `0.699253` | `0.000000` | `9` |
| `rmsprop` | `0.1` | `0.1` | `0.682540` | `0.715759` *(OOD tuned `0.03`)* | `-0.033219` | `10` |
| `lion` | `0.1` | `0.1` | `0.681315` | `0.681315` | `0.000000` | `10` |
| `sign_sgd` | `0.1` | `0.1` | `0.626402` | `0.705182` *(OOD tuned `0.03`)* | `-0.078780` | `4` |
| `sgd` | `0.1` | `0.1` | `0.548703` | `0.548703` | `0.000000` | `3` |
| `momentum` | `0.01` | `0.01` | `0.546301` | `0.658693` *(OOD tuned `0.1`)* | `-0.112392` | `7` |
| `nesterov` | `0.003` | `0.003` | `0.407196` | `0.659519` *(OOD tuned `0.1`)* | `-0.252323` | `11` |

### 5.4 Honest Scientific Interpretation (`v2_frozen_lr`)

1. **Throughput leap is real (`45.42x` Protocol B, `~13.0x` Protocol A):** Rust zero-copy bytecode VM + AVX2/SSE4.2 + Rayon turns 2-second symbolic search on Windows x86_64 from `11.2` evaluations (`AMDE_V6_Full`, `5.406 evals/s`) into `493.0` evaluations (`V7_Omega_Compute`, `245.556 evals/s`). Historical WSL2 `v1` recorded `246.063 evals/s` vs `4.982` (`49.39x`).
2. **Parsimony & Protocol B competitiveness:** `V7_Omega_Compute` (`0.690861`, median `0.711933`, `15.4` nodes) narrows the gap vs `Optuna_TPE_Parametric` (`0.701450`, median `0.704438`) and outperforms `AMDE_V6_Full` (`0.613140`) and `Random` (`0.566384`) descriptively on mean, while in low-budget Protocol A (`60` evals) `V7_Baseline_ff4c195` (`0.647722`) and `Optuna_TPE_Parametric` (`0.700826`) exceed `V7_Omega` (`0.613289`).
3. **Zero statistical superiority claim at `n=5`:** All Holm-adjusted permutation p-values vs baselines are `>= 0.25` (`INCONCLUSIVE_NO_SIGNIFICANT_DIFF`).
4. **`Optuna_TPE_Parametric` (`0.701`) and human `adam` (`0.721`) remain ahead of `V7_Omega` (`0.691`):** Parameterized tuning over known adaptive templates remains ahead of unconstrained zero-prior graph discovery at 60–500 evaluations.
5. **Hardware & Track Caveats:** AVX-512F and ARM NEON codepaths exist behind compile/runtime guards (`#[target_feature(...)]` + runtime CPUID / `is_aarch64_feature_detected!`) but were NOT executed on physical AVX-512 or ARM silicon locally; Track 7.2 approximate LSH deduplication remains disabled in `omega_default()` after hurting Validation mean (`0.5828` vs `0.5898`).

### 5.5 Scientific Forensic Reconciliation

- **Throughput Formula:** In `omega_confirmatory_v2_frozen_lr.json` (Protocol B, `time_budget_s=2.0`, 5 seeds `[11, 23, 37, 53, 71]`, `workers=4`), `V7_Omega_Compute` averaged `493.0` evals in `2.0076 s` (`245.556 evals/s`) vs `AMDE_V6_Full` at `5.406 evals/s` (`11.2` evals in `2.0701 s`) -> **`45.42x`** evaluation-throughput multiplier (engineering execution rate, **not** `45.42x` better discovery quality).
- **Superseded `v1` Provenance:** `reports/v7/omega_confirmatory_v1.json` remains preserved untouched in git history and the manifest as the pre-remediation V7 Alpha artifact; all comparisons for `v7.1.0` rely on `reports/v7/omega_confirmatory_v2_frozen_lr.json` where `val_best_lr == frozen_lr == confirmatory_best_lr` for all 9 human baselines and all candidate searches.
- **Statistical Power Floor (`n=5`):** With `n=5` paired seeds, the minimum possible two-sided exact sign-flip `p_raw` is $2/2^5 = 0.0625$; after Holm adjustment across 4–5 baselines, $p_{\text{holm}} < 0.05$ is mathematically unreachable ($p_{\text{holm}} \ge 0.25$), so **every paired confirmatory comparison is strictly `INCONCLUSIVE_NO_SIGNIFICANT_DIFF`**.
- **Suite Separation & SHA-256 Scope:** Development Rounds 1–5 exposed `OOD1..OOD8`; Phase 4 track selection used strictly `Discovery -> Validation`; Phase 6 `C1..C8` (`CONFIRMATORY_SUITE_SHA256 = 1c937f30a31fcd907d3067503df40a9a21b7bb0f134f9bee13a890ba3c4eccff`) ran with single-use `ConfirmatoryOODGuard`. **SHA-256 hashing verifies suite definition identity and task-ID disjointness; it does NOT cryptographically prove that holdout code/problems were never accessed out-of-band on a local developer machine.**
