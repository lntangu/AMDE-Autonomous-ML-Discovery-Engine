# AMDE v6 Universal Adaptive Hardware Architecture

**Campaign:** `AMDE-V6-UNIVERSAL-ADAPTIVE-HARDWARE`  
**Version:** `6.0.0b1` (Public Beta)  
**Verified Host:** Intel Core i7-8850H (3 physical / 6 logical threads, Linux x86-64 WSL2, AVX/AVX2/FMA/SSE4.2, 11,962.1 MiB RAM, PyTorch 2.14.1+cpu)  
**Benchmark Artifact:** [`benchmarks/v6_hardware_matrix/results/host_benchmark_results.json`](../benchmarks/v6_hardware_matrix/results/host_benchmark_results.json)

---

## 1. Executive Summary & Evidence Classification

AMDE v6 replaces single-path recursive AST execution with a four-layer hardware-adaptive architecture spanning constrained laptops, container-quota environments, mainstream desktops, and high-core/accelerator systems. Every design choice is anchored in runtime profiling (`cProfile` + `tracemalloc`) and measured crossover experiments rather than speculative heuristics.

Throughout all v6 reports and artifacts, evidence is partitioned strictly into five explicit categories:

1. **Verified Host Measurements:** Executed directly on the development machine (`is_simulated=False`, i7-8850H, 6 logical threads, 11,962.1 MiB RAM).
2. **Affinity-Emulated Host Runs:** Executed on the same host with OS scheduler constraints (`os.sched_setaffinity`) simulating 2-core (`low_resource`) and 4-core (`balanced`) CPUs while retaining identical workloads, seeds, and search budgets (`budget=40, seed=11`).
3. **Simulated Hardware Profiles (`is_simulated=True`):** Deterministic unit tests and planner matrices generated via `make_simulated_capabilities(...)` for Tier 0–4, ARM64, and Apple Silicon MPS logic validation.
4. **CI Platform Qualification:** Ubuntu (GCC, Python 3.10–3.12) and Windows (MSVC, Python 3.10–3.12) automated build and test verification via GitHub Actions.
5. **Untested Hardware & Theoretical Expectations:** Hardware physically unavailable on the development machine (Apple Silicon M2 MPS, Linux ARM64 Neoverse, physical CUDA GPUs with CUDA-enabled PyTorch, and 16–32 core workstations). Zero fabricated runtime numbers are reported for untested devices.

---

## 2. Profiled Bottleneck Baseline

Initial profiling via `cProfile` and `tracemalloc` on `SE_QDM_Engine().run(build_discovery_tasks(), budget=40, seed=11)` established the exact runtime distribution before optimization:

- **Total profiled wall time:** `110.919s` (`17,820,950` Python function calls under profiler overhead; unprofiled `reference_ast` E2E baseline on warm process = `14.890s`).
- **`evaluate_program_on_tasks`:** `105.833s` (**95.4%** of total runtime).
- **`step_program` (recursive AST interpreter `eval_ir_node`):** `91.786s` (**82.8%** of total runtime), dominated by:
  - Recursive tree traversal & dispatch in `eval_ir_node`: **49.0%**
  - Repeated finiteness/bounds sanitization (`_ensure_finite_array`): **26.2%**
  - Scalar reduction overhead (`np.mean`): **10.9%**
  - Array broadcast coercion (`np.broadcast_to`): **8.3%**

Because `step_program` accounted for 82.8% of total runtime (inside `evaluate_program_on_tasks` at 95.4%), optimization focused first on eliminating AST recursion, repeated temporary allocations, and NumPy dispatch overhead on small-to-medium optimizer state vectors.

---

## 3. Four-Layer Adaptive Architecture

```text
+-------------------------------------------------------------------------+
| 1. Runtime Hardware Detection   [src/amde/v6/hardware.py]               |
|    - CPU cores (physical/logical), affinity mask, cgroup v1/v2 quotas   |
|    - ISA flags (x86 /proc/cpuinfo, Win kernel32, macOS sysctl, ARM64)   |
|    - Safe GPU probe (skips `import torch` if +cpu wheel detected)       |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 2. Resource-Adaptive Scheduler  [src/amde/v6/scheduler.py]              |
|    - Profiles: auto | low_resource | balanced | high_performance        |
|    - Scoped BLAS/OpenMP thread governance (`scoped_thread_limits`)      |
|    - Non-monopolizing RAM & worker caps; never silently cuts budget     |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 3. Adaptive Execution Planner   [src/amde/v6/planner.py]                |
|    - Measured dim/workload crossover selection:                         |
|      dim<=16: pure_python | 16<dim<4096: native_c | >=4096: numpy/gpu   |
|    - Sequential vs ProcessPoolExecutor based on `tasks_pickleable`      |
+-------------------------------------------------------------------------+
                                    |
                                    v
+-------------------------------------------------------------------------+
| 4. Compiled AlgIR Backends      [src/amde/v6/backends.py & _native/]    |
|    - Immutable cached bytecode (`_compile_triad`, 32-byte `AlgInstr`)   |
|    - 5 backends: reference_ast, pure_python, compiled_numpy, native_c,  |
|      torch_gpu (lazy) + deterministic failover chain (`execute_step`)   |
+-------------------------------------------------------------------------+
```

### 3.1 Layer 1: Portable Runtime Hardware Detection (`src/amde/v6/hardware.py`)

- **`HardwareTier` (0–4) & `classify_hardware_tier`:**
  - `tier_0_constrained`: `(effective_cpu_cores <= 2 or effective_ram_gb < 6.0)` and no usable GPU.
  - `tier_1_entry`: `effective_cpu_cores <= 4`, `effective_ram_gb < 14.0`, and no usable GPU.
  - `tier_2_mainstream`: Default consumer/mainstream configuration (including verified 6-core / 11.7 GiB host).
  - `tier_3_high_perf`: `>= 12` cores & `>= 24` GiB RAM with `>= 6` GiB GPU (or `>= 16` cores), or `>= 12` GiB GPU & `>= 32` GiB RAM.
  - `tier_4_workstation`: `>= 16` cores & `>= 48` GiB RAM with `>= 12` GiB GPU (or CPU-only `>= 16C / >= 48GB`).
- **Quota & Affinity Awareness:** Reads `os.sched_getaffinity(0)` and container cgroup v2 (`cpu.max`, `memory.max`) / cgroup v1 (`cpu.cfs_quota_us`, `cpu.cfs_period_us`, `memory.limit_in_bytes`) to compute `effective_cpu_cores` and `effective_ram_mb`.
- **Fail-Safe GPU Probe (`_detect_gpu`):** Checks `importlib.util.find_spec("torch")` wrapped safely against blocked-module hooks. Before importing PyTorch (which added ~2.2s latency on host tests), checks `importlib.metadata.version("torch")`; when `+cpu` is detected (e.g., `Quadro P2000` driver visible via `nvidia-smi` alongside `torch 2.14.1+cpu`), accurately reports `gpu_available=False`, `gpu_backend="none"` without spurious GPU initialization.
- **Detection Overhead:** Cached singleton via `detect_hardware_capabilities(force_refresh=False)`; measured cold host probe time = `132.622 ms` (`<= 155 ms`).

### 3.2 Layer 2: Resource-Adaptive Scheduler (`src/amde/v6/scheduler.py`)

`build_resource_plan` maps `HardwareCapabilities` and `ExecutionProfile` (`auto`, `low_resource`, `balanced`, `high_performance`) + optional `ResourceOverrides` into an immutable `ResourcePlan`:

| Profile | Worker Policy | BLAS Threads | Memory Budget Cap | Multiprocessing | GPU Usage |
|---|---|---|---|---|---|
| `low_resource` | `1` | `1` | `min(512 MB, 35% avail)` | Disabled | Disabled |
| `balanced` | `min(4, cores // 2)` (`>=1`) | `1` if multi-worker else `<=2` | `min(4096 MB, 50% avail)` | Only if `cores >= 4` & `avail >= 2048 MB` | Tier 2–4 only |
| `high_performance` | `cores - 1` (if `cores > 2`) | `1` if multi-worker else `cores` | `75% avail` (`>= 512 MB`) | Only if `cores >= 4` & `avail >= 2048 MB` | Allowed if usable |

- **`scoped_thread_limits(blas_threads)`:** Context manager bounding `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` (and `torch.set_num_threads` if Torch is already loaded) and restoring previous state cleanly on exit.
- **Scientific Integrity Guarantee:** Scheduler never alters evaluation budgets, seeds, or validation gates silently; explicit user budget changes emit a clear `budget_change_notice`.

### 3.3 Layer 3: Compiled AlgIR Register-Machine Bytecode & Multi-Backend Execution (`src/amde/v6/backends.py` & `src/amde/v6/_native/`)

`compile_program(program)` flattens `(m_expr, v_expr, delta_expr)` via a hashable-key `@functools.lru_cache(maxsize=4096)` function `_compile_triad(m_expr, v_expr, delta_expr)` into `CompiledAlgIR`:

- Fixed input registers `0..9` (`g, x, m, v, prev_g, prev_x, t, lr, gn, xn`) and temporary SSA registers `10..95`.
- Fixed 32-byte packed instruction layout (`struct.Struct("=BBBBiiiiId")` matching packed C `AlgInstr` struct verified by `amde_algir_instr_bytes() == 32`).
- **Five Coexisting Backends (`SUPPORTED_BACKENDS`):**
  1. `reference_ast`: Unmodified `eval_ir_node` AST interpreter, retained permanently for differential and adversarial correctness checks.
  2. `pure_python`: Flat register VM operating directly on Python floats/lists (optimal for `dim <= 16` where NumPy C-API / `ctypes` marshaling outweighs vector loop work).
  3. `compiled_numpy`: Flat register VM with fused input/output bounds & finiteness checks using NumPy arrays (optimal for `dim >= 4096` where OpenBLAS/SIMD beats portable scalar C99).
  4. `native_c`: Dual-provider ISO C99 register VM releasing the GIL during `amde_algir_step`:
     - **Single-source C core (`algir_core.c`):** Strict ISO C99, zero VLAs, zero `-march=native`, stack-allocated scratch (`ALG_STACK_SCRATCH_DOUBLES = 4096`) with heap `malloc` fallback for larger register sets, identical finite/clamp semantics (`EPS = 1e-8`, `MAX_ABS_VALUE = 1e12`).
     - **CPython buffer extension (`algir_kernel.c` -> `_algir_native`):** Zero-copy `Py_buffer` protocol wrapped in `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS`.
     - **Portable ctypes fallback (`_algir_core.{so,dll,dylib}`):** Requires zero `Python.h` headers (vital on systems lacking `python3-dev` such as the local WSL2 Python 3.14 environment) with cached C instruction buffer pointers (`_CODE_PTR_CACHE`).
  5. `torch_gpu`: Strictly lazy `import torch` path for CUDA / Apple MPS on large dimensions/batches; zero startup tax when unused.
- **Deterministic Failover (`execute_step`):** Executes the selected backend and walks `fallback_chain` upon infrastructure failure, while explicitly re-raising `CandidateDivergenceError` without fallback so mathematically invalid candidate optimizers are never masked.

### 3.4 Dual Wheel & Compiler-Free Portability (`setup.py`, `pyproject.toml`)

`OptionalBuildExt` compiles:
1. Portable shared library `_algir_core.{so,dll,dylib}` via `gcc`/`clang`/`cc` (`-O3 -std=c99 -shared -fPIC`) on POSIX or isolated temp-dir `cl /nologo /O2 /LD` on MSVC Windows (avoiding MinGW/PATH GCC conflicts and `.obj`/`.lib` wheel pollution).
2. Optional CPython C-API extension `amde.v6._algir_native` (`optional=True`).
3. Clean pure-Python wheel when `AMDE_DISABLE_NATIVE_BUILD=1` or when no compiler is installed; both native and pure-Python distributions passed `python3 -m build` and `twine check --strict`.

### 3.5 CLI Integration (`src/amde/v6/cli.py`)

- `amde-v6 hardware [--profile ...] [--dim N] [--batch B] [--json]` inspects live detected capabilities, active resource plan, native ABI status, and adaptive dispatch decision.
- `amde-v6 demo [--budget N] [--seed S] [--profile ...]` applies the chosen resource profile and reports active execution metadata cleanly.

---

## 4. Evidence Audit Addendum (v2 Packaging, WSL2 Topology & Real-Path Checks)

- **`setup.py` `AdaptiveBdistWheel` Tag Hardening:** After `build`, inspects built binaries in `build_lib` so **no-compiler builds without `AMDE_DISABLE_NATIVE_BUILD=1`** still produce genuine `*-py3-none-any.whl` (`Root-Is-Purelib: true`, zero compiled binaries), while `_algir_core.so`-only builds emit `*-py3-none-linux_x86_64.whl` and `Python.h` C-API extension builds emit `cpXY-cpXY-<plat>`. Verified inside isolated virtual environments in [`dual_wheel_forensic_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/dual_wheel_forensic_audit_v2.json).
- **WSL2 Virtualized CPU Disclosure:** Physical Intel i7-8850H silicon is 6C/12T; Linux/WSL2 under Hyper-V exposes `3` physical / `6` logical CPUs (`lscpu`).
- **Real-Path GIL & Routing Proof:** Verified empirically in [`host_matched_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json) and [`AMDE_V6_FINAL_PERFORMANCE_QUALIFICATION_AUDIT.md`](./AMDE_V6_FINAL_PERFORMANCE_QUALIFICATION_AUDIT.md).
