# AMDE v6 Cross-Hardware Benchmark Report

**Campaign:** `AMDE-V6-UNIVERSAL-ADAPTIVE-HARDWARE`  
**Benchmark Harness:** [`benchmarks/v6_hardware_matrix/run_hardware_benchmark.py`](../benchmarks/v6_hardware_matrix/run_hardware_benchmark.py)  
**Machine-Readable Results:** [`benchmarks/v6_hardware_matrix/results/host_benchmark_results.json`](../benchmarks/v6_hardware_matrix/results/host_benchmark_results.json)  
**Generated Timestamp (host run):** `2026-12-07T08:44:48Z` (simulated matrix refreshed after Tier 0/1 classification fix)

---

## 1. Benchmark Discipline & Environment

To prevent measurement drift, thermal distortion, and misleading microbenchmark extrapolations:

- **Interleaved Trials:** Each `(optimizer, dim)` cell runs cold-start timing plus interleaved steady-state trials (`5` trials for `dim <= 8192`, `3` trials for `dim = 65536`; `80` steps/trial for `dim <= 1024`, `40` for `dim = 8192`, `20` for `dim = 65536`), reporting **median**, **P90**, and **IQR**.
- **Correctness Parity Gate:** Every backend is verified directly against `reference_ast` (`ir.eval_ir_node`), measuring `max_abs_err_vs_ref` on updated parameters `x_next` and update delta.
- **E2E Discovery Parity:** All `SE_QDM_Engine` configurations run identical inputs (`build_discovery_tasks()`, `budget=40`, `seed=11`), verifying identical `best_fitness` and `structural_hash()`.
- **Resource Bounds:** Host benchmarks obey the `<= 6` logical cores and `<= 8 GB` RAM constraint.

### Verified Host Configuration (`is_simulated = false`)

| Property | Observed Value |
|---|---|
| CPU | `Intel(R) Core(TM) i7-8850H CPU @ 2.60GHz` (`x86_64`, Linux WSL2) |
| Cores / Affinity | `3` physical / `6` logical / `6` OS affinity (`tier_2_mainstream`) |
| ISA Flags | `sse2`, `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma` |
| System RAM | `11,962.1 MiB` total / `9,601.6 MiB` available |
| GPU Hardware / Runtime | `Quadro P2000 (4096 MiB, CC 6.1)` present; **PyTorch `2.14.1+cpu`** -> `gpu_available=false` |
| Python / NumPy / BLAS | Python `3.14.4`, NumPy `2.5.4` (`scipy-openblas`) |
| Native C99 Provider | `ctypes_cdll` (`_algir_core.so`, `instr_bytes=32`, `gil_released=true`) |
| Host Probe Latency | `132.622 ms` cold (cached thereafter) |

---

## 2. Verified Host Kernel Sweep (Adam, Lion, RMSProp)

All 84 kernel sweep measurements achieved **`max_abs_err_vs_ref <= 4.44e-16`** (exact `0.0` on `pure_python`, `compiled_numpy`, and Lion). Lower `us/step` is faster.

### 2.1 Adam Optimizer (`us/step`, Median / P90 & Speedup vs `reference_ast`)

| Dim | `reference_ast` Med (P90) | `pure_python` Med (P90) | `compiled_numpy` Med (P90) | `native_c` Med (P90) | `adaptive_auto` (Chosen) | Max Abs Err |
|---:|---:|---:|---:|---:|---|---:|
| `8` | `186.42` (`261.46`) | `54.17` (`69.78`) | `79.01` (`105.30`) | `50.91` (`72.44`) | `62.61` (`pure_python`, **2.98x**) | `0.0` |
| `32` | `190.47` (`193.40`) | `108.22` (`112.21`) | `74.87` (`78.73`) | **`51.77`** (`54.28`) | `50.80` (`native_c`, **3.75x**) | `1.39e-17` |
| `128` | `194.72` (`335.19`) | `402.33` (`513.33`) | `127.80` (`149.68`) | **`84.03`** (`91.36`) | `79.55` (`native_c`, **2.45x**) | `2.78e-17` |
| `1024` | `251.59` (`395.45`) | `2480.26` (`2968.04`) | `101.26` (`112.97`) | **`76.38`** (`101.49`) | `83.21` (`native_c`, **3.02x**) | `2.22e-16` |
| `8192` | `485.76` (`534.65`) | `20064.22` (`20506.95`) | **`238.87`** (`257.51`) | `264.77` (`273.09`) | `239.75` (`compiled_numpy`, **2.03x**) | `0.0` (`auto`) / `4.44e-16` (`C`) |
| `65536` | — *(omitted above 8192)* | — | **`1680.32`** (`1695.56`) | `3256.45` (`3263.40`) | `1669.25` (`compiled_numpy`) | `0.0` (`auto`) / `4.44e-16` (`C`) |

### 2.2 Lion Optimizer (`us/step`, Median / P90)

| Dim | `reference_ast` Med (P90) | `pure_python` Med (P90) | `compiled_numpy` Med (P90) | `native_c` Med (P90) | `adaptive_auto` (Chosen) | Max Abs Err |
|---:|---:|---:|---:|---:|---|---:|
| `8` | `148.67` (`197.57`) | **`30.43`** (`52.10`) | `38.25` (`62.95`) | `79.41` (`80.69`) | `51.57` (`pure_python`, **2.88x**) | `0.0` |
| `32` | `123.60` (`126.17`) | `62.00` (`62.78`) | **`38.89`** (`40.22`) | `45.19` (`505.20`) | `46.93` (`native_c`, **2.63x**) | `0.0` |
| `128` | `126.32` (`130.18`) | `184.97` (`188.31`) | **`40.64`** (`45.96`) | `47.50` (`49.19`) | `47.57` (`native_c`, **2.66x**) | `0.0` |
| `1024` | `167.15` (`184.86`) | `1371.87` (`1430.26`) | **`55.44`** (`58.16`) | `61.87` (`65.22`) | `61.17` (`native_c`, **2.73x**) | `0.0` |
| `8192` | `319.52` (`322.30`) | `10914.57` (`11716.96`) | **`139.57`** (`140.72`) | `158.85` (`168.57`) | `142.01` (`compiled_numpy`, **2.25x**) | `0.0` |
| `65536` | — | — | **`1059.87`** (`1097.75`) | `1468.84` (`1715.63`) | `1027.84` (`compiled_numpy`) | `0.0` |

### 2.3 RMSProp Optimizer (`us/step`, Median / P90)

| Dim | `reference_ast` Med (P90) | `pure_python` Med (P90) | `compiled_numpy` Med (P90) | `native_c` Med (P90) | `adaptive_auto` (Chosen) | Max Abs Err |
|---:|---:|---:|---:|---:|---|---:|
| `8` | `149.87` (`222.50`) | **`36.96`** (`85.37`) | `52.77` (`74.98`) | `48.00` (`75.46`) | `35.57` (`pure_python`, **4.21x**) | `0.0` |
| `32` | `146.20` (`147.84`) | `75.27` (`77.02`) | `53.75` (`53.90`) | **`46.83`** (`47.83`) | `45.61` (`native_c`, **3.21x**) | `2.22e-16` |
| `128` | `146.81` (`149.86`) | `231.97` (`234.20`) | `53.71` (`54.22`) | **`48.72`** (`124.76`) | `48.03` (`native_c`, **3.06x**) | `1.11e-16` |
| `1024` | `186.44` (`203.24`) | `1753.01` (`1810.28`) | `74.82` (`80.19`) | **`67.99`** (`74.70`) | `67.91` (`native_c`, **2.75x**) | `4.44e-16` |
| `8192` | `378.73` (`408.06`) | `13951.05` (`14069.78`) | **`190.51`** (`256.34`) | `207.86` (`296.69`) | `178.10` (`compiled_numpy`, **2.13x**) | `0.0` (`auto`) / `4.44e-16` (`C`) |
| `65536` | — | — | **`1209.79`** (`1438.84`) | `1513.23` (`1674.99`) | `1161.66` (`compiled_numpy`) | `0.0` (`auto`) / `4.44e-16` (`C`) |

---

## 3. End-to-End `SE_QDM_Engine` Discovery Comparison (Verified & Affinity-Emulated Host)

All runs below evaluate `SE_QDM_Engine(...).run(build_discovery_tasks(), budget=40, seed=11)` across Verified Host and OS-affinity-emulated host modes (`os.sched_setaffinity`). Every configuration produced **exact scientific parity**: `best_fitness = 0.591616` and structural hash `53a0ae4b50a306f796b2276751c04f5b0b00fc99d88bdc27ec40f307a8b7024c`.

| Label | Classification | Profile / Backend | Affinity Cores | Median (s) | P90 (s) | IQR (s) | Speedup vs `reference_ast` | Evals/s | CPU Util (%) | Peak RSS (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_reference_ast` | `verified_host` | `auto` / `reference_ast` | 6 | `14.890` | `14.890` | `0.000` | `1.00x` | `2.69` | `103.4%` | `240.63` |
| `fallback_compiled_numpy_no_c` | `verified_host` | `balanced` / `pure_python` | 6 | `7.252` | `7.427` | `0.136` | **`2.05x`** | `5.52` | `100.0%` | `240.65` |
| `adaptive_auto_native_c` | `verified_host` | `auto` / `pure_python` | 6 | `7.213` | `7.363` | `0.134` | **`2.06x`** | `5.55` | `100.0%` | `240.65` |
| `emulated_tier0_2cores_low_resource` | `affinity_emulated_host` | `low_resource` / `pure_python` | 2 | `7.178` | `7.327` | `0.133` | **`2.07x`** | `5.57` | `100.0%` | `240.65` |
| `emulated_midrange_4cores_balanced` | `affinity_emulated_host` | `balanced` / `pure_python` | 4 | `7.169` | `7.287` | `0.118` | **`2.08x`** | `5.58` | `100.0%` | `240.65` |
| `high_performance_all_cores` | `verified_host` | `high_performance` / `pure_python` | 6 | `7.232` | `7.235` | `0.055` | **`2.06x`** | `5.53` | `99.8%` | `240.65` |

*Analysis:* The `build_discovery_tasks()` suite consists of low-to-moderate dimensional tasks (`max_dim = 12`), where the planner accurately picks `pure_python` over `native_c`/`compiled_numpy` and sequential mode (`batch_size=1`). The E2E speedup settles at **2.05x–2.08x** (`14.890s -> 7.169s–7.252s`) because objective/gradient closures (`loss_and_grad`), E-graph canonicalization, and MAP-Elites updates run alongside `step_program` (Amdahl bound on the 55% step share once finite/compile overhead is removed).

---

## 4. Multi-Core Process Scaling & Thread-Contention Finding (`Verified Host`)

Batch candidate evaluation (`16` candidates evaluated over `build_discovery_tasks()` using pickleable named-suite reconstruction via `_eval_program_on_named_suite` and `OPENBLAS_NUM_THREADS=1`):

| Backend Suite | Workers | Parallel Mode | Median (s) | P90 (s) | Throughput (cand/s) | Scaling Speedup | RSS (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| `balanced_auto` (`pure_python`) | 1 | `sequential` | `1.1818` | `1.3323` | `13.54` | `1.00x` | `240.65` |
| `balanced_auto` (`pure_python`) | 2 | `processes` | `0.6478` | `3.0762` | `24.70` | `1.82x` | `240.87` |
| `balanced_auto` (`pure_python`) | 4 | `processes` | `0.4454` | `0.4532` | `35.92` | `2.65x` | `240.87` |
| `balanced_auto` (`pure_python`) | 6 | `processes` | **`0.3479`** | `0.3599` | **`45.99`** | **`3.40x`** | `240.87` |
| `compiled_numpy` | 1 | `sequential` | `1.1664` | `1.1779` | `13.72` | `1.00x` | `240.87` |
| `compiled_numpy` | 2 | `processes` | `0.6881` | `0.7584` | `23.25` | `1.70x` | `240.87` |
| `compiled_numpy` | 4 | `processes` | `0.5364` | `0.5423` | `29.83` | `2.17x` | `240.87` |
| `compiled_numpy` | 6 | `processes` | **`0.3620`** | `0.4072` | **`44.19`** | **`3.22x`** | `240.87` |

*Honest Negative Finding — Threading Regression Avoided:* Prior host experiments using `ThreadPoolExecutor` over closure-based `OptimizationTask` objects degraded throughput (`0.73x–0.80x` vs sequential, ~`1.45s` vs `1.15s`) because of GIL contention in Python closures and OpenBLAS internal thread pool lock contention. Furthermore, closure `loss_and_grad` functions trigger `PicklingError` under `ProcessPoolExecutor`. Isolating named suites into `_eval_program_on_named_suite` with `OPENBLAS_NUM_THREADS=1` eliminated both bottlenecks and delivered **`3.40x`** speedup on 3 physical / 6 logical cores (`1.1818s -> 0.3479s`).

---

## 5. Simulated Tier 0–4, ARM64 & macOS Planner Verification (`is_simulated = true`)

These rows verify `classify_hardware_tier`, `build_resource_plan`, and `AdaptiveExecutionPlanner` logic via `make_simulated_capabilities(..., is_simulated=True)` and are **not** physical hardware speed measurements:

| Simulated Profile (`is_simulated=True`) | Classified Tier | Effective Profile | Max Workers | RAM Cap (MiB) | `dim=10, b=1` | `dim=512, b=16` | `dim=100k, b=16` |
|---|---|---|---:|---:|---|---|---|
| `Tier0_Constrained_2C_4GB_SSE2` | `tier_0_constrained` | `low_resource` | 1 | `512.0` | `pure_python` / `seq (1)` | `compiled_numpy` / `seq (1)` | `compiled_numpy` / `seq (1)` |
| `Tier1_Entry_4C_8GB_AVX2` | `tier_1_entry` | `balanced` | 2 | `2750.0` | `pure_python` / `seq (1)` | `native_c` / `proc (2)` | `compiled_numpy` / `proc (2)` |
| `Tier2_Mainstream_8C_16GB_NoGPU` | `tier_2_mainstream` | `balanced` | 4 | `4096.0` | `pure_python` / `seq (1)` | `native_c` / `proc (4)` | `compiled_numpy` / `proc (4)` |
| `Tier3_HighPerf_16C_32GB_EntryGPU_6GB` | `tier_3_high_perf` | `high_performance` | 15 | `19500.0` | `pure_python` / `seq (1)` | `native_c` / `proc (15)` | `torch_gpu` / `proc (15)` |
| `Tier4_Workstation_32C_128GB_GPU_24GB` | `tier_4_workstation` | `high_performance` | 31 (16 b16) | `82500.0` | `pure_python` / `seq (1)` | `native_c` / `proc (16)` | `torch_gpu` / `proc (16)` |
| `Linux_ARM64_Neoverse_8C_16GB` | `tier_2_mainstream` | `balanced` | 4 | `4096.0` | `pure_python` / `seq (1)` | `native_c` / `proc (4)` | `compiled_numpy` / `proc (4)` |
| `macOS_ARM64_M2_8C_16GB_MPS` | `tier_2_mainstream` | `balanced` | 4 | `4096.0` | `pure_python` / `seq (1)` | `native_c` / `proc (4)` | `torch_gpu` / `proc (4)` |

---

## 6. Untested Hardware & Theoretical Expectations

- **Untested on physical devices:**
  - Apple Silicon (`darwin/arm64`) and PyTorch MPS (`torch.backends.mps`).
  - Linux ARM64 servers (`aarch64` Neoverse / Graviton).
  - Discrete CUDA GPU workstations (`torch.cuda.is_available() == True`) under real `torch_gpu` execution.
  - Physical 16–32 core high-core-count CPUs (Tier 3–4) and NUMA multi-socket machines.
- **Theoretical Expectations (Explicitly Unverified Locally):**
  - On CUDA/MPS devices for `dim >= 65,536` with long horizons (`>= 1M` step-elements), `torch_gpu` is expected to amortize kernel launch + host-device copy latency relative to CPU NumPy; for `dim <= 1024`, CPU execution remains strictly lower-latency and avoids unnecessary GPU allocation.
  - On ARM64/NEON or AVX-512 systems, the exact `LARGE_VEC_NUMPY_CROSSOVER_DIM = 4096` boundary between portable `-O3` C99 and BLAS-linked NumPy may shift slightly depending on compiler auto-vectorization flags vs NumPy's runtime SIMD dispatch.

---

## 7. Evidence Audit Addendum (v2 Matched Interleaved & GIL Validation)

To resolve `trials=1` baseline weakness and cross-affinity baseline comparison in Section 3 above (whose original `v1` values remain preserved intact), [`host_matched_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json) adds **1 cold + 5 interleaved warm runs** under **identical same-affinity baselines**:

- **WSL2 Topology Clarification:** Physical silicon is Intel Core i7-8850H (6C/12T), while Microsoft Hyper-V / WSL2 exposes **3 cores / 6 logical CPUs** (`lscpu`). Affinity `2`/`4` runs are strictly `affinity_emulated_host`.
- **Same-Affinity Matched E2E (`build_discovery_tasks()`, `max_dim=12`, `budget=40`, `seed=11`):**
  - `6 CPUs`: `reference_ast` `14.5586s` vs `adaptive_auto` (`pure_python`) `7.4981s` (**`1.942x`**, P90 `7.5744s`, IQR `0.1354s`) vs `native_c` `7.8923s` (`1.845x`) vs `compiled_numpy` `8.6418s` (`1.685x`).
  - `4 CPUs` (`affinity_emulated`): `reference_ast` `14.6563s` vs `adaptive_auto` (`pure_python`) `7.4091s` (**`1.978x`**, P90 `7.5203s`, IQR `0.1502s`).
  - `2 CPUs` (`affinity_emulated`): `reference_ast` `14.8043s` vs `adaptive_auto` (`pure_python`) `7.4017s` (**`2.000x`**, P90 `7.4595s`, IQR `0.0680s`).
- **Matched `dim=128` E2E (`budget=16`, `seed=11`):** `reference_ast` `3.2321s` -> `adaptive_auto` (`native_c`) **`1.7481s` (`1.849x`)**, while forcing `pure_python` regresses to `5.2690s` (`0.613x`).
- **GIL-Release Empirical Proof:** `native_c` achieves `1.622x` 2-thread speedup (`0.0825s -> 0.0508s` at `dim=8192`), while `pure_python` stays GIL-bound (`0.932x` on threads) and uses `ProcessPoolExecutor` (`3.40x` across 6 workers).
- **Full Audit Report:** See [`AMDE_V6_FINAL_PERFORMANCE_QUALIFICATION_AUDIT.md`](./AMDE_V6_FINAL_PERFORMANCE_QUALIFICATION_AUDIT.md).
