# AMDE v6 Final Performance Evidence Audit & Qualification Report

**Audited Baseline Commit:** `01fb40e7f3da39ec1cbc963f9bee6db804817f52` (branch `research/amde-v6-public-beta`, PR #17 -> `release-amde-automl`)  
**Previous Artifacts Preserved:** [`host_benchmark_results.json`](../benchmarks/v6_hardware_matrix/results/host_benchmark_results.json) (v1), [`host_matched_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json) (v2), [`dual_wheel_forensic_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/dual_wheel_forensic_audit_v2.json) (v2)  
**Audit Harness Scripts:** [`run_matched_audit.py`](../benchmarks/v6_hardware_matrix/run_matched_audit.py), [`verify_dual_wheels.py`](../benchmarks/v6_hardware_matrix/verify_dual_wheels.py)

---

## 1. Executive Summary & Honest Qualification Verdict

| Qualification Axis | Status | Precise Scope & Boundaries |
|---|---|---|
| **Performance-qualified on tested host** | **YES (Bounded Scope)** | `1.942x` (`6C`), `1.978x` (`4C`), `2.000x` (`2C`) median E2E speedup on `build_discovery_tasks()` (`max_dim=12`, 5 interleaved trials vs same-affinity `reference_ast`); `1.849x` median E2E speedup on `dim=128` via `native_c`; `1.622x` 2-thread GIL-release speedup on `native_c` (`dim=8192`); `3.40x` process-pool scaling (`6` workers, pickleable batch). **Not** universal across all dims or unverified hardware. |
| **Correctness-qualified across tested CI environments** | **YES** | Identical `best_fitness` & `structural_hash()` across all backends; differential max error `<= 5.55e-17` on baseline ops / `<= 4.44e-16` across kernel sweep; `native_c` passes all adversarial checks (`adam`, `lion`, `rmsprop`); **8/8** GitHub `AMDE CI` jobs PASS on Ubuntu 3.10–3.12 & Windows 3.10–3.12 (`01fb40e`) + re-verified after audit fixes. |
| **Packaging-qualified for pure-Python & native builds** | **YES** | Fixed `AdaptiveBdistWheel` in `setup.py`: BOTH `AMDE_DISABLE_NATIVE_BUILD=1` AND no-compiler builds (without the env var) emit genuine `*-py3-none-any.whl` (`Root-Is-Purelib: true`, 0 binaries). Native build emits platform-specific `*-py3-none-linux_x86_64.whl` containing `_algir_core.so`, verified in isolated venvs outside repo checkout + `twine check --strict`. |
| **Hardware-adaptive** | **Verified locally + Simulated elsewhere** | Verified on Linux/WSL2 host (`6/4/2` CPU affinity, `dim=12` -> `pure_python`, `dim=128` -> `native_c`, CPU-only `+cpu` PyTorch / blocked-torch fallback). Untested tiers (Tier 3–4 GPU, CUDA/MPS execution, Linux ARM64, macOS) remain **simulated dispatch only** (`is_simulated=True`) plus CI cross-OS validation. |

*Non-Overclaim Statement:* Nothing in this performance qualification demonstrates or claims algorithmic superiority over AlphaEvolve, The AI Scientist, or other discovery systems, nor universal speedup or universal hardware qualification beyond the tested environment.

---

## 2. Host Topology & Hardware Distinction (WSL2 vs Physical Silicon)

Captured directly in [`host_matched_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json):

| Attribute | Physical Silicon Specification | Visible to Tested Linux/WSL2 Guest (`is_simulated=false`) |
|---|---|---|
| CPU Model | `Intel(R) Core(TM) i7-8850H CPU @ 2.60GHz` (6C / 12T hardware) | Hypervisor `Microsoft` (WSL2 `6.18.33.2-microsoft-standard-WSL2`): **3 cores / 6 logical CPUs** (`os.sched_getaffinity = 6`) |
| ISA Features | x86-64 + SSE2/SSE4.1/SSE4.2/AVX/AVX2/FMA | Same visible flags (`avx`, `avx2`, `fma`, `sse2`, `sse4_1`, `sse4_2`) |
| Memory | Host laptop RAM | **`11,962.1 MiB`** total / `10,121.9 MiB` available inside WSL2 guest |
| GPU Hardware / Stack | `Quadro P2000 (4096.0 MiB, CC 6.1)` present on host | Visible via `nvidia-smi`, but installed **PyTorch `2.14.1+cpu`** is CPU-only -> `gpu_available=false`, `gpu_backend="none"` |
| Native C99 Provider | Not pre-installed (`Python.h` absent locally) | `ctypes_cdll` (`_algir_core.so`, `instr_bytes=32`, `gil_released=true`) |

- **Affinity-Constrained Runs (`4` & `2` logical CPUs):** Strictly labeled `affinity_emulated_host` — NOT physical 2-core/4-core laptops.
- **Simulated Profiles (`Tier 0–4`, ARM64, CUDA, MPS):** Explicitly tagged `is_simulated=True`; zero performance numbers fabricated.

---

## 3. Matched Paired Interleaved E2E Benchmark (`v2`, 5 Repetitions per Config)

Earlier v1 measurements ran `trials=1` for `reference_ast` (`14.890s`) on `6` cores and compared `2`-core / `4`-core runs back to that single `6`-core baseline. `run_matched_audit.py` corrects this gap completely using **1 cold + 5 interleaved warm runs** under **identical affinity, task suite, `budget=40`, `seed=11`, `blas_threads=1`**:

### 3.1 `build_discovery_tasks()` (`max_dim=12`, `budget=40`, `seed=11`, Same-Affinity Comparison)

Exact parity across all runs: `evals_consumed = 40`, `best_fitness = 0.591616`, `program_hash = 53a0ae4b50a306f796b2276751c04f5b0b00fc99d88bdc27ec40f307a8b7024c`.

| Affinity | Mode (`Classification`) | Selected Backend | Cold (s) | Warm Med (s) | P90 (s) | IQR (s) | Speedup vs Same-Affinity Ref (Min–Max Bounds) | CPU (%) | Peak RSS (MiB) |
|---:|---|---|---:|---:|---:|---:|---|---:|---:|
| **6 CPUs** | `reference_ast` (`verified_host`) | `reference_ast` | `15.2431` | `14.5586` | `15.1040` | `0.2136` | `1.000x` (`0.941x–1.063x`) | `100.0%` | `240.55` |
| **6 CPUs** | **`adaptive_auto`** (`verified_host`) | **`pure_python`** | `7.2183` | **`7.4981`** | `7.5744` | `0.1354` | **`1.942x`** (`1.903x–2.080x`) | `100.0%` | `240.55` |
| **6 CPUs** | `pure_python` (`verified_host`) | `pure_python` | `7.5813` | `7.4064` | `7.4364` | `0.0485` | `1.966x` (`1.942x–2.105x`) | `100.0%` | `240.55` |
| **6 CPUs** | `native_c` (`verified_host`) | `native_c` | `8.3708` | `7.8923` | `7.9869` | `0.1179` | `1.845x` (`1.809x–1.989x`) | `100.1%` | `240.55` |
| **6 CPUs** | `compiled_numpy` (`verified_host`) | `compiled_numpy` | `8.3847` | `8.6418` | `8.6954` | `0.0855` | `1.685x` (`1.657x–1.807x`) | `99.9%` | `240.00` |
| **4 CPUs** | `reference_ast` (`affinity_emulated`) | `reference_ast` | `15.2441` | `14.6563` | `14.8062` | `0.0647` | `1.000x` (`0.968x–1.033x`) | `100.0%` | `239.83` |
| **4 CPUs** | **`adaptive_auto`** (`affinity_emulated`) | **`pure_python`** | `7.3047` | **`7.4091`** | `7.5203` | `0.1502` | **`1.978x`** (`1.915x–2.037x`) | `99.9%` | `239.83` |
| **4 CPUs** | `pure_python` (`affinity_emulated`) | `pure_python` | `7.4812` | `7.4744` | `7.8689` | `0.2968` | `1.961x` (`1.810x–2.029x`) | `100.0%` | `239.83` |
| **4 CPUs** | `compiled_numpy` (`affinity_emulated`) | `compiled_numpy` | `8.4707` | `8.5761` | `8.8947` | `0.1215` | `1.709x` (`1.595x–1.758x`) | `100.0%` | `239.83` |
| **2 CPUs** | `reference_ast` (`affinity_emulated`) | `reference_ast` | `14.8298` | `14.8043` | `15.0263` | `0.1130` | `1.000x` (`0.972x–1.029x`) | `100.0%` | `239.84` |
| **2 CPUs** | **`adaptive_auto`** (`affinity_emulated`) | **`pure_python`** | `7.7899` | **`7.4017`** | `7.4595` | `0.0680` | **`2.000x`** (`1.963x–2.082x`) | `99.9%` | `239.84` |
| **2 CPUs** | `pure_python` (`affinity_emulated`) | `pure_python` | `7.3645` | `7.3631` | `7.4908` | `0.1415` | `2.011x` (`1.957x–2.090x`) | `100.0%` | `239.84` |
| **2 CPUs** | `compiled_numpy` (`affinity_emulated`) | `compiled_numpy` | `8.4613` | `8.5849` | `8.7102` | `0.2377` | `1.724x` (`1.687x–1.795x`) | `100.0%` | `239.84` |

**Key Audit Findings on `max_dim=12` Discovery:**
- On all 3 core counts, `adaptive_auto` accurately selects `pure_python` (`dim <= 16`) and beats both `native_c` (`7.8923s`) and `compiled_numpy` (`8.6418s`), confirming the planner did not mis-route `max_dim=12` into slower native/NumPy marshaling.
- **Variability Note:** Sample size is `5` warm trials inside a single WSL2 VM (`iqr_s = 0.049s–0.297s`); single-worker E2E stays CPU-bound at ~100% of 1 logical core (`240 MiB` RSS), so 2C/4C/6C sequential medians (`7.40s–7.50s`) match within WSL2 jitter.

### 3.2 Matched Medium-Dim (`dim=128`, `budget=16`, `seed=11`) — Real `native_c` Path Verification

3-task `dim=128` suite (`D_Q128`, `D_R128`, `D_Ras128`), 1 cold + 5 interleaved warm runs, exact parity (`best_fitness = 0.666106`, `program_hash = 53a0ae4b50a306f796b2276751c04f5b0b00fc99d88bdc27ec40f307a8b7024c`, RSS `241.70 MiB`):

| Mode Label | Selected Backend | Cold (s) | Warm Med (s) | P90 (s) | IQR (s) | Speedup vs `reference_ast` |
|---|---|---:|---:|---:|---:|---:|
| `reference_ast` | `reference_ast` | `3.3663` | `3.2321` | `3.4181` | `0.0738` | `1.000x` |
| `pure_python` | `pure_python` | `5.4177` | `5.2690` | `5.3211` | `0.0285` | **`0.613x` (regression if forced!)** |
| `compiled_numpy` | `compiled_numpy` | `1.9277` | `1.8057` | `1.9200` | `0.0466` | `1.790x` |
| `native_c` | `native_c` | `1.7242` | `1.7883` | `1.9105` | `0.1827` | `1.807x` |
| **`adaptive_auto`** | **`native_c`** | `1.5843` | **`1.7481`** | `1.7974` | `0.0156` | **`1.849x`** |

Forcing `pure_python` at `dim=128` causes an actual **`0.613x` slowdown**, proving why thresholded adaptive switching (`16 < dim < 4096 -> native_c`) is necessary for real end-to-end workloads.

---

## 4. Empirical GIL-Release, Adversarial Checks & Fallback Integrity

- **GIL-Release Measurement (`ThreadPoolExecutor`, 2 concurrent streams, 5 interleaved trials):**
  - `native_c` (`dim=8192`, `160` steps/stream): `1` thread median **`0.0825s`** (`P90 = 0.0884s`) -> `2` threads median **`0.0508s`** (`P90 = 0.0722s`) = **`1.622x`** threaded speedup, empirically verifying real GIL release inside `amde_algir_step`.
  - `pure_python` (`dim=256`, `60` steps/stream): `1` thread median **`0.0753s`** -> `2` threads median **`0.0808s`** = **`0.932x`** (remains GIL-bound under threads). Multi-core parallelism on `pure_python` is therefore routed exclusively through `ProcessPoolExecutor` on pickleable named suites (`3.40x` measured across 6 workers in `v1`).
- **Adversarial & Fallback Matrix (`host_matched_audit_v2.json`):**
  - `run_adversarial_checks` (`adam`, `lion`, `rmsprop`): **`reference_ast`, `compiled_numpy`, and `native_c` all PASS 100%**.
  - Forcing `pure_python` on `adam` passes all mathematical checks (`differential_agreement: true`, `max_abs_diff = 0.0`, `zero_grad_finite: true`, `extreme_gradient_stability: true`, `convex_quadratic_descent: true`) and fails ONLY `linear_dimension_scaling` at `dim=5000` (`123.3ms > 100.0ms`), matching expectations because `pure_python` is never dispatched for `dim > 16`.
  - Simulated `native_c` `OSError` falls back to `compiled_numpy` (`fallback_used=True`), and `CandidateDivergenceError` propagates unmasked.

---

## 5. Dual-Wheel & No-Compiler Forensic Validation (`v2`)

Previously, `setup.py` cleared `ext_modules` only when `AMDE_DISABLE_NATIVE_BUILD=1` was set; if a compiler simply didn't exist, setuptools could emit a misleading platform wheel tag even without native binaries. `AdaptiveBdistWheel` in [`setup.py`](../setup.py) now inspects actual built artifacts inside `build_lib` after `build` and sets wheel tags and `Root-Is-Purelib` dynamically.

Verified outside the repository checkout inside fresh isolated virtualenvs ([`dual_wheel_forensic_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/dual_wheel_forensic_audit_v2.json)):

| Build Case | Wheel Filename | `Root-Is-Purelib` | `Tag` | Binaries Inside Wheel | Venv Import Path Isolated | `native_c_available` | Fallback / Native Engine Parity (`budget=6, seed=11`) |
|---|---|---|---|---|---|---:|---|
| **A:** `AMDE_DISABLE_NATIVE_BUILD=1` | `amde_automl-6.0.0b1-py3-none-any.whl` | `true` | `py3-none-any` | None (`0`) | Yes (`/tmp/.../venv/...`) | `false` | `best_fitness = 0.655111` (`pure_python`, hash `1723de59...`) |
| **B:** No compiler (`CC=/nonexistent`, stripped `PATH`), **env unset**, `torch` blocked | `amde_automl-6.0.0b1-py3-none-any.whl` | `true` | `py3-none-any` | None (`0`) | Yes (`/tmp/.../venv/...`) | `false` (`torch_installed=false`) | `best_fitness = 0.655111` (`pure_python`, hash `1723de59...`) |
| **C:** Default native C99 build | `amde_automl-6.0.0b1-py3-none-linux_x86_64.whl` | `false` | `py3-none-linux_x86_64` | `amde/v6/_native/_algir_core.so` | Yes (`/tmp/.../venv/...`) | `true` (`ctypes_cdll`) | Differential `<= 5.55e-17`, adversarial checks PASS, `best_fitness = 0.655111` |

Note: `py3-none-linux_x86_64` in Case C is strictly accurate because `_algir_core.so` is loaded via `ctypes.CDLL` (platform-specific `.so`, zero Python C-API version lock when `Python.h` is absent), while builds where `_algir_native` compiles against `Python.h` retain `cpXY-cpXY-<plat>`.

---

## 6. Git Branch Strategy & Release Scope Audit

- **Why `research/amde-v6-hotpath-optimization` did not exist:** PR #17 (`https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/17`) was already open from `research/amde-v6-public-beta` into `release-amde-automl`. Universal hardware optimization was added incrementally on `research/amde-v6-public-beta` (`eeb0c641 -> 01fb40e7 -> audit commit`) rather than splitting onto an orphaned branch, avoiding duplicate PR churn and preserving CI continuity on PR #17.
- **Reviewability:** The optimization + audit diff is self-contained inside `setup.py`, `pyproject.toml`, `.gitignore`, `src/amde/v6/{hardware,scheduler,planner,backends,_native/*}`, `benchmarks/v6_hardware_matrix/`, `tests/unit/test_v6_{hardware_detection,adaptive_dispatch}.py`, and `reports/AMDE_V6_*`. Raw Campaign 2 artifacts (`research/v6/artifacts/*`) remain bitwise identical.
- **Release Gate:** PR #17 remains open and **unmerged**; no release has been published.
