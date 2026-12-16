# AMDE 7.1.1 GPU & Hybrid CPU+GPU Classification & Telemetry Report (Deliverable 8)

**Version:** `7.1.1`
**Candidate Commit SHA:** `ec8511d5132a15242add9f53ab856ccd276101f5` (`stabilization/amde-v7.1.1`, baseline `20aada9e491cbb28c97492c481b9b749451c75ae`)
**Host Hardware:** Intel Core i7-8850H (3 physical / 6 logical cores, `avx2+fma`), 11,962 MiB RAM, NVIDIA Quadro P2000 (4,096 MiB VRAM, Pascal `sm_61`, driver `582.78`), Vulkan `wgpu` exposing only Mesa `llvmpipe` (CPU software rasterizer).
**Machine-Readable Companion:** [`GPU_HYBRID_TELEMETRY.json`](GPU_HYBRID_TELEMETRY.json)

---

## 1. Canonical Section 7 L0–L6 GPU Qualification Scale

| Level | Section 7 Definition |
|---|---|
| **L0** | No usable GPU backend |
| **L1** | Device detected |
| **L2** | Memory allocation verified |
| **L3** | GPU kernels executed |
| **L4** | Real model training/inference workload executed |
| **L5** | Correctly integrated into AMDE search and model evaluation |
| **L6** | Production-qualified GPU execution with correctness, resource and failure handling evidence |

> **Runtime Telemetry Contract Note:** Internal runtime telemetry (`polyglot_telemetry["execution_level"]`) emits legacy strings (`"L0"`, `"L2"`, `"L4"`) for backward compatibility with existing unit tests (`tests/unit/test_v7_1_1_native_and_hardware.py:141` and `tests/unit/test_v7_1_1_parallel_and_budgets.py:142`). On the canonical Section 7 qualification scale above, `"L4"` hybrid/GPU engine runs correspond to **Section 7 `L5 / L6`**, while **Hybrid CPU+GPU Concurrent Overlap** is reported separately in Section 3 (`hybrid_cpu_gpu_overlap_evidence`).

---

## 2. Subsystem-by-Subsystem Honest Section 7 Classification

| Subsystem | Default Mode | Opt-In / Capable Level (Section 7) | Verified Host Behavior (`Quadro P2000`, `sm_61`) & Boundaries |
|---|---|---|---|
| `AMDEClassifier` / `AMDERegressor` (`device="cpu"`, default) | **L0** | **L0** | Strictly CPU-only (`cuda_used=false`), zero mandatory CUDA. |
| `AMDEClassifier` / `AMDERegressor` (`device="gpu"` / `"hybrid"` / `"auto"`) | **L0** (opt-in) | **L5 / L6** (`xgboost`, `catboost` CUDA) | **L5:** Integrated in `AMDE4Engine` + `StandardEvaluationPipeline` (`xgboost`/`catboost` on `cuda:0`, `155 MB` VRAM). **L6:** Correctness parity vs CPU (`mean_abs_prob_diff=0.045304`, matching accuracy `0.9337`), `nvidia-smi` / `gpu_memory_mb` telemetry, `BUG-CHAL-01` fix (`AMDE_DISABLE_GPU=1` with `device="gpu"` now raises `RuntimeError` explicitly without stale cache or silent CPU fallback), and `device="hybrid"`/`"auto"` clean **L0** fallback when CUDA is disabled (`evaluations=4`, `gpu_candidates_executed=0`). |
| Standalone `XGBoost CUDA` / `CatBoost GPU` | — | **L4** | Real GPU model training/inference verified on `Quadro P2000` (`xgboost 2.1.4` `cuda:0`, `catboost 1.2.10` `gpu`). |
| `amde.models.torch_trainer` (AMDE2) | **L0** (here) | **L4-capable** (`sm_75+`) | In `/home/lnta/apex_env` (`torch 2.14.1+cu130`, compiled for `sm_75..sm_120`), detects `Quadro P2000` (**L1**), probes kernel execution, catches `cudaErrorNoKernelImageForDevice` (`AcceleratorError`) honestly, reports `hardware_profile_cuda_available=false`, and falls back cleanly to CPU (**L0**, `2989.1 ms`, val metric `0.9008`). PyTorch `sm_75+` CUDA kernels: **NOT VERIFIED** on this host. |
| `amde.v6.backends.step_torch_gpu` | **L0** (here) | **L4-capable** (`sm_75+`) | Rejects incompatible `sm_61` CUDA kernel honestly (`RuntimeError: CUDA device detected but PyTorch CUDA kernel execution is incompatible/unavailable`) and falls back to `compiled_numpy` (**L0**) with `max_abs_diff = 0.0`. |
| `amde.v7.runtime.AMDEComputeRuntime` / `amde_acr` (`wgpu`) | **L0** (here) | **L3-capable** (CUDA-free GPU compute kernels, *not* L4) | Strictly `cuda_used=false`. Rejects Mesa `llvmpipe` software adapter for implicit GPU benchmarking (`executed=false`, `"No physical GPU adapter detected; software adapters are never benchmarked implicitly"`) and executes CPU SIMD `avx2+fma` fallback (`12.7931 ms`, `max_abs_diff=0.0`). Physical Vulkan/WGPU GPU hardware: **NOT VERIFIED** on this host. |

### 2.1 Unavailable Hardware / SIMD — `NOT VERIFIED` Declaration
The following hardware/ISA targets are absent on the qualification host and are explicitly **`NOT VERIFIED`** locally:
- `AVX-512` (`avx512f=false` on Intel Core i7-8850H)
- `ARM NEON` (`neon=false` on `x86_64`)
- `Apple MPS` (macOS Metal)
- Physical `Vulkan`/`WGPU` discrete or integrated GPU (`llvmpipe` software rasterizer only)
- PyTorch `sm_75+` CUDA kernels (`Quadro P2000` is `sm_61`)
- Multi-GPU execution (`UNSUPPORTED` / `NOT VERIFIED`)
- Windows AMD64 local execution (CI workflows only; `NOT VERIFIED` on this Linux host)

---

## 3. Separate Hybrid CPU+GPU Concurrent Overlap Evidence (`hybrid_cpu_gpu_overlap_evidence`)

Concurrent CPU+GPU execution is tracked separately from the Section 7 L0–L6 qualification scale:

### 3.1 `AMDE4Engine` `device="hybrid"` on `Quadro P2000`
- **Total elapsed:** `17.602 s`, incumbent score `0.97632`, runtime `polyglot_telemetry["execution_level"] = "L4"` (Section 7 qualification level: **L5/L6**)
- **Candidates executed:** `2` GPU (`xgboost` `cuda:0` `1.676 s`, `catboost` `cuda:0` `3.540 s`, `155.0 MB` VRAM) + `4` CPU (`lgbm`, `tree_ensemble` ×2, `kernel_svc`)
- **Simultaneous overlap:** **`cpu_gpu_overlap_ms = 4999.049 ms`** across distinct OS worker PIDs (`46718`, `46745`, `46758`)
- **Simulated no-GPU degradation (`AMDE_DISABLE_GPU=1`):** `execution_level="L0"`, `gpu_candidates_executed=0`, `cpu_candidates_executed=4`, `evaluations=4`
- **Strict GPU failure (`BUG-CHAL-01` fix on `ec8511d5`):** `AMDE_DISABLE_GPU=1` with `device="gpu"` now raises `RuntimeError` immediately in both `AMDE4Engine` and `AMDEClassifier`/`AMDERegressor` without mutating prior fitted state (`BUG-CHAL-04`).

### 3.2 Standalone `Quadro P2000` CUDA + Concurrent `AMDEClassifier` CPU Overlap
- **XGBoost CUDA vs CPU parity:** `xgb_cuda_ms=1431.794 ms` (`acc=0.9337`, `nvidia-smi` util `31%`, VRAM `55 MB`) vs `xgb_cpu_ms=428.857 ms` (`acc=0.9337`, `mean_abs_prob_diff=0.045304`).
- **Simultaneous CPU+GPU Overlap (`PID 26013` GPU + `PID 26018` CPU):**
  - GPU worker (`XGBoost CUDA + CatBoost GPU`, Section 7 **L4**): `duration_ms = 9584.696 ms` (`start_rel=2542.88 ms`, `end_rel=12127.57 ms`, `xgb_acc=0.9705`, `cb_acc=0.9696`)
  - CPU worker (`AMDEClassifier` **L0**): `duration_ms = 4395.730 ms` (`start_rel=2607.71 ms`, `end_rel=7003.44 ms`, `acc=0.7375`)
  - **Measured Simultaneous Overlap:** **`4395.73 ms`** (`simultaneous_execution_verified = true`, `distinct_os_pids = true`)
  - **`nvidia-smi` Telemetry (97 samples):** Peak GPU utilization **`66.0%`**, peak VRAM **`3314.0 MB`** (non-mocked real device telemetry).
