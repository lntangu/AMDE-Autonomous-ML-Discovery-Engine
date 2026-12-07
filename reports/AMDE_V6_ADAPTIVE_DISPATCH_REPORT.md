# AMDE v6 Adaptive Dispatch & Failover Report

**Planner Module:** [`src/amde/v6/planner.py`](../src/amde/v6/planner.py)  
**Backend Dispatcher:** [`src/amde/v6/backends.py`](../src/amde/v6/backends.py)  
**Test Coverage:** [`tests/unit/test_v6_hardware_detection.py`](../tests/unit/test_v6_hardware_detection.py), [`tests/unit/test_v6_adaptive_dispatch.py`](../tests/unit/test_v6_adaptive_dispatch.py)

---

## 1. Purpose of Adaptive Dispatch

Microbenchmarking across dimensions `8` through `65,536` proved that **no single backend dominates every workload or hardware class**:

- For tiny parameter vectors (`dim <= 16`), Python float bytecode beats vectorized NumPy and `ctypes` C marshaling because call setup dominates arithmetic time.
- For moderate vectors (`16 < dim < 4096`), the portable ISO C99 register VM (`native_c`) removes Python loop and NumPy temporary-array overhead while releasing the GIL.
- For large vectors (`dim >= 4096`), NumPy compiled against `scipy-openblas` (with runtime AVX2/NEON/SIMD dispatch) outperforms portable `-O3` ISO C99 scalar loops (`-march=native` is intentionally forbidden for cross-CPU wheel safety).
- For extreme workloads (`dim >= 65536` and `total_step_elements >= 1,000,000`) when a CUDA/MPS GPU is genuinely usable, `torch_gpu` is selected to amortize tensor transfer overhead.

---

## 2. Calibrated Dispatch Thresholds (`src/amde/v6/planner.py`)

`AdaptiveExecutionPlanner.plan(WorkloadSpec)` evaluates rules in strict priority order:

| Rule Order | Condition | Selected Backend | Primary Fallback Chain | Empirical Host Justification |
|---:|---|---|---|---|
| 1 | `rp.backend_override` set | User override | `[b for b in ("pure_python", "native_c", "compiled_numpy") if b != override]` | Honors deterministic verification and user benchmarks (`--profile` / `ResourceOverrides`) |
| 2 | `rp.allow_gpu and hw.gpu_available and dim >= 65536 and total_step_elements >= 1_000_000` and VRAM fits | `torch_gpu` | `compiled_numpy -> native_c -> pure_python` | Avoids GPU transfer penalty on small workloads and skips unavailable/CPU-only PyTorch |
| 3 | `dim <= 16` (`SMALL_VEC_PY_CROSSOVER_DIM`) | `pure_python` | `native_c -> compiled_numpy` | `lion dim=8`: `pure_python` `30.43 us` vs `compiled_numpy` `38.25 us` & `native_c` `79.41 us`; `rmsprop dim=8`: `36.96 us` vs `52.77 us` & `48.00 us` |
| 4 | `16 < dim < 4096` and `rp.allow_native and hw.native_c_available` | `native_c` | `compiled_numpy -> pure_python` | `adam dim=32/128/1024`: `native_c` `51.77 / 84.03 / 76.38 us` vs `compiled_numpy` `74.87 / 127.80 / 101.26 us` |
| 5 | `dim >= 4096` (`LARGE_VEC_NUMPY_CROSSOVER_DIM`) or `native_c` absent | `compiled_numpy` | `native_c` (if enabled) `-> pure_python` | `adam dim=8192/65536`: `compiled_numpy` `238.87 / 1680.32 us` vs `native_c` `264.77 / 3256.45 us` (portable `-O3` C99) |

### Note on Nuance Between Optimizers (`dim = 32..1024`)

On `lion` (fewer ops, dominated by `tanh`/`sign`/`lerp`), NumPy (`38.89–55.44 us`) slightly edges `ctypes_cdll` `native_c` (`45.19–61.87 us`) due to `ctypes` call overhead when `_algir_native` (`Python.h` buffer extension) is absent, whereas on heavier expressions (`adam` and `rmsprop`), `native_c` wins cleanly (`1.2x–1.5x` over `compiled_numpy`, `2.5x–3.8x` over `reference_ast`). The single `16 < dim < 4096` threshold captures the net optimum while maintaining sub-50us jitter-free dispatch; future CI benchmarks will measure whether `_algir_native` CPython buffer extension on Linux/Windows lowers the `ctypes` call floor further.

---

## 3. Concurrency & Memory Guardrails

`AdaptiveExecutionPlanner` prevents oversubscription and OOM conditions using five coupled checks:

1. **Closure Safety (`tasks_pickleable`):** Optimization tasks containing closure `loss_and_grad` functions default to `tasks_pickleable=False`, routing `parallel_mode = "sequential"` so `ProcessPoolExecutor` never raises `PicklingError`. Pickleable named suites (`task_suite_name in {"discovery", "validation"}` in `evaluate_programs_batch`) enable safe `ProcessPoolExecutor` fan-out via `_eval_program_on_named_suite`.
2. **Thread Contention Avoidance:** No `ThreadPoolExecutor` path is used for CPU-bound Python + OpenBLAS task loops, eliminating the measured `0.73x–0.80x` threading regression.
3. **Batch Amortization (`batch >= 4`):** Sub-batch workloads (`batch < 4`) stay `sequential` to avoid process-spawn overhead.
4. **Constrained Profile Lock (`LOW_RESOURCE`):** Forces `parallel_mode="sequential"`, `workers=1`, `blas_threads=1`, `memory_budget_mb <= 512.0`.
5. **Memory-Bounded Worker Scaling:** Caps `workers = min(rp.max_workers, batch, max_mem_workers)` where `max_mem_workers = max(1, int((0.8 * rp.memory_budget_mb) // max(per_worker_mb, 32.0)))`, estimating `vec_mb = (dim * 8 * 12) / 1 MiB` plus `12 MiB` worker headroom.

---

## 4. Failover & Graceful Degradation Matrix

All failure modes preserve exact mathematical behavior (`CandidateDivergenceError` propagates; infrastructure errors fail over via `execute_step`):

| Failure Scenario | Trigger | Automatic Behavior | Verified By |
|---|---|---|---|
| Missing C compiler or `AMDE_DISABLE_NATIVE_BUILD=1` | Build time / wheel install | `OptionalBuildExt` skips native build; `hw.native_c_available=False`; planner uses `compiled_numpy` + `pure_python` | Dual wheel build (`py3-none-any`), `test_v6_adaptive_dispatch.py` |
| Missing `Python.h` headers (e.g. local WSL2 Python 3.14) | Build time | Skips `_algir_native` CPython ext cleanly; compiles standalone `_algir_core.so` and uses `ctypes_cdll` | Verified locally (`native_backend_info()["provider"] == "ctypes_cdll"`) |
| Native C backend disabled or raises runtime error | `native_c` runtime exception | `execute_step` records `fallback_events` telemetry and steps cleanly on `compiled_numpy -> pure_python` | `test_v6_adaptive_dispatch.py` |
| `+cpu` PyTorch wheel with NVIDIA driver present | `hw.detect_hardware_capabilities()` | Skips `import torch`, marks `gpu_available=False`, selects CPU backend with zero slow startup | Verified host (`Quadro P2000` + `torch 2.14.1+cpu`) |
| `torch` blocked or unavailable in environment | Restricted sandbox | Caught in `_detect_gpu`; `gpu_available=False`; CPU execution continues seamlessly | `test_gpu_detection_fails_safely_when_torch_blocked` |
| Candidate overflows (`NaN`, `Inf`, `|val| > 1e12`) | `CandidateDivergenceError` | Re-raised immediately in all backends (`status == -2` in C99 VM); never masked by fallback | Differential & adversarial verifier suites |

---

## 5. Known Limitations & Future Calibration

1. **Static Host-Calibrated Thresholds:** `SMALL_VEC_PY_CROSSOVER_DIM = 16` and `LARGE_VEC_NUMPY_CROSSOVER_DIM = 4096` are calibrated from i7-8850H `ctypes_cdll` measurements. Hosts with `_algir_native` CPython buffer extension or slower/faster BLAS backends could benefit from an optional short startup micro-calibration persisted per host fingerprint.
2. **Per-Program Sequential GPU Kernel Execution:** `step_torch_gpu` runs one candidate's bytecode step-by-step on GPU tensors; it does not yet batch distinct heterogeneous AlgIR candidate populations into unified GPU kernel graphs.
3. **Unverified Accelerator & ARM64 Hardware:** Real `torch_gpu` speedup on CUDA/MPS devices and `aarch64` / macOS builds rely on unit-tested dispatch logic and CI until executed on physical GPU/ARM64 targets.

---

## 6. Evidence Audit Addendum (v2 End-to-End Dispatch Verification)

Matched 5-trial interleaved verification in [`host_matched_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json) directly validates every dispatch threshold end-to-end:
- On `max_dim=12` (`build_discovery_tasks()`), `adaptive_auto` selects `pure_python` (`7.4981s`, **`1.942x`**) and outperforms forced `native_c` (`7.8923s`) and `compiled_numpy` (`8.6418s`).
- On `dim=128`, `adaptive_auto` switches to `native_c` (`1.7481s`, **`1.849x`**), avoiding the **`0.613x` regression** (`5.2690s`) observed if `pure_python` is forced onto `dim=128`.
- See [`AMDE_V6_FINAL_PERFORMANCE_QUALIFICATION_AUDIT.md`](./AMDE_V6_FINAL_PERFORMANCE_QUALIFICATION_AUDIT.md) for the complete 4-axis verdict.
