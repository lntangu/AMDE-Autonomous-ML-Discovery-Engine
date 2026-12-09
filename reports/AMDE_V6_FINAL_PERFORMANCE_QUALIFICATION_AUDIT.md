# AMDE v6 Final Performance Evidence Audit & Qualification Report

**Audited History:** `01fb40e7f3da39ec1cbc963f9bee6db804817f52` (8/8 CI) -> `6b8012c69a72bf2021b8dd485fd9b64848d930fe` (`7/8` — failed Ubuntu 22.04 / Python 3.12 fallback parity) -> `476646ce8748d755a488723b4d760ea392862ed8` (**8/8 CI PASS**) -> `f1624925ff80b410f6d77e586c191a7726584bd3` (**8/8 CI PASS on BOTH `pull_request` & `push` + Web Beta `1/1` PASS**, `research/amde-v6-public-beta`, PR #17 -> `release-amde-automl`)  
**Evidence Artifacts:** [`host_benchmark_results.json`](../benchmarks/v6_hardware_matrix/results/host_benchmark_results.json) (v1), [`host_matched_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/host_matched_audit_v2.json) (v2), [`dual_wheel_forensic_audit_v2.json`](../benchmarks/v6_hardware_matrix/results/dual_wheel_forensic_audit_v2.json) (v2), [`adversarial_and_py312_parity_audit_v3.json`](../benchmarks/v6_hardware_matrix/results/adversarial_and_py312_parity_audit_v3.json) (v3)  
**Audit Harness Scripts:** [`run_matched_audit.py`](../benchmarks/v6_hardware_matrix/run_matched_audit.py), [`verify_dual_wheels.py`](../benchmarks/v6_hardware_matrix/verify_dual_wheels.py), [`run_py312_and_adversarial_audit_v3.py`](../benchmarks/v6_hardware_matrix/run_py312_and_adversarial_audit_v3.py)

---

## 1. Executive Summary & Honest Qualification Verdict

| Qualification Axis | Status | Precise Scope & Boundaries |
|---|---|---|
| **Performance-qualified on tested host** | **YES (Bounded Scope)** | Pre-repair matched 5-trial interleaved (`v2`): `1.942x` (`6C`), `1.978x` (`4C`), `2.000x` (`2C`) on `build_discovery_tasks()`, `1.849x` on `dim=128` via `native_c`, `1.622x` 2-thread GIL-release speedup (`dim=8192`), `3.40x` process-pool scaling (`6` workers). Post-repair 3-trial check (`v3`): **`1.894x`** (`14.4798s -> 7.6452s`) with identical `best_fitness` and structural hash. **Not** universal across all dims or unverified hardware. |
| **Correctness-qualified across tested CI environments** | **YES (Verified on `476646ce`)** | Local qualification `463/463` unit + `14/14` integration + `863/863` SHA-256 PASS; Python `3.12.15` (`numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`) reproduces `0.000e+00` bitwise error across `pure_python` & `compiled_numpy`; GitHub Actions passed **8/8** on BOTH `AMDE CI` `pull_request` (`47850970379`) and `AMDE CI` `push` (`47850958038`), plus `Validate and Mirror Free Web Beta` (`47850970378`). |
| **Packaging-qualified for pure-Python & native builds** | **YES** | `AdaptiveBdistWheel` in `setup.py`: BOTH `AMDE_DISABLE_NATIVE_BUILD=1` AND no-compiler builds (without env var) emit genuine `*-py3-none-any.whl` (`Root-Is-Purelib: true`, 0 binaries). Native build emits platform-specific `*-py3-none-linux_x86_64.whl` containing `_algir_core.so`, verified in isolated venvs outside repo checkout + `twine check --strict`. |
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

---

## 7. Python 3.12 CI Fallback Parity Forensic Repair & Full Adversarial Breakdown (`v3`)

### 7.1 Blocked Failure on Commit `6b8012c`

On commit `6b8012c69a72bf2021b8dd485fd9b64848d930fe`, both GitHub `AMDE CI` workflows (`pull_request` run `47802369225` and `push` run `47802359500`) finished **`7/8`** because `test (ubuntu-22.04, 3.12)` failed deterministically at:

```text
tests.unit.test_v6_adaptive_dispatch.V6AdaptiveDispatchTests.test_no_cuda_no_torch_no_native_full_engine_fallback
AssertionError: 0.655125 != 0.655121 (within 6 places, diff=4e-6)
```

### 7.2 Exact Root Cause

Step-by-step trajectory tracing in a reproduced Python `3.12.15` environment (`numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`) proved this was **not** candidate-ranking divergence or RNG leakage, but **floating-point reduction-order amplification**:

1. At `seed=11, budget=6`, both `pure_python` and `reference_ast` selected the exact same winner (candidate #20, `1723de5902b3b95f6a65931c4789471ecd721718f5710c687041938fa5ecc87b`: `delta_t = clip_sym(div_pos(g, max(g, 2)), log1p_abs(mean_dot(prev_g, x)))`) and identical trajectory `[0.647191, ..., 0.655111]`.
2. On task `D1_ill_cond_quad` (`cond=1000, dim=10, 60 steps`) at `lr=0.1`, `lr * lambda_max = 100 >> 2` makes optimization steps chaotically sensitive along stiff eigenvectors.
3. In `src/amde/v6/ir.py` (`reference_ast`), `mean_dot`, `rms_norm`, `mean_abs`, `gn`, and `xn` reduce via NumPy `np.mean(...)` (SIMD/pairwise tree). In `src/amde/v6/backends.py`, `pure_python` previously used CPython `sum(...) / dim` (which uses Neumaier compensated summation starting in Python 3.12) and left-to-right `g_sq`/`x_sq`, plus `math.tanh` vs NumPy 2.5.5 SIMD `np.tanh` (`2.22e-16` diff on 25% of vector inputs). Meanwhile `compiled_numpy` used OpenBLAS `np.dot(...) / size` instead of `np.mean`.
4. A single `4.44e-16` (`1 ULP`) difference in `mean_dot` at step `11`/`18` grew to `4.15e-6` (`pure_python`) and `3.14e-5` (`compiled_numpy`) in final `x` by step `59`, producing a `4e-6` score delta when GitHub's `ubuntu-22.04` Xeon/EPYC OpenBLAS `np.linalg.qr` rounded near a step boundary.

### 7.3 Code Repair & Python 3.12 Reproduction (`adversarial_and_py312_parity_audit_v3.json`)

- **Code Fix (`src/amde/v6/backends.py`):**
  - Added `uses_gn` and `uses_xn` flags to `CompiledAlgIR` (`_compile_triad`).
  - Aligned `mean_dot`, `rms_norm`, `mean_abs`, `gn`, `xn` in `pure_python` and `compiled_numpy` to `np.add.reduce(...) / dim` (bitwise identical to `np.mean` across `1,600` test trials and `3.14x` faster than Python `np.mean` wrapper) and aligned `pure_python` vector `tanh` to `np.tanh(...)` while keeping pure-Python `max_abs`.
- **Regression Test (`tests/unit/test_v6_adaptive_dispatch.py`):** Added `test_chaotic_ill_conditioned_reduction_parity_pure_python_and_numpy` enforcing `max_err <= 1e-12` over 60 steps on `D1_ill_cond_quad` (`cond=1000, lr=0.1`). Kept `places=6` and `seed=11` strictly intact in `test_no_cuda_no_torch_no_native_full_engine_fallback`.
- **Python `3.12.15` (`numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`) Results:**
  - `16/16` hardware & dispatch tests PASS (`16.217s`).
  - `5/5` repeated fallback engine runs match **bit-for-bit**: `best_fitness = 0.655111` (`abs_diff = 0.0`), `D1_ill_cond_quad final_loss = 97.996476 == 97.996476`, identical `hash = 1723de5902b3b95f...`.
  - Direct 60-step `D1_ill_cond_quad` & 80-step `D2_rosenbrock` parity: **`max_x_err = 0.0`, `max_d_err = 0.0`** for both `pure_python` and `compiled_numpy`.
- **Post-Fix E2E Non-Regression (`build_discovery_tasks()`, `budget=40, seed=11`):**
  - `reference_ast`: `14.4798s` | `adaptive_auto` (`pure_python`): **`7.6452s` (`1.894x`)** | `pure_python`: `7.7522s` (`1.868x`), exact fitness `0.591616` & hash `53a0ae4b50a306f7...`.

### 7.4 Full Per-Backend, Per-Optimizer Adversarial Diagnostics (`v3`)

[`run_matched_audit.py`](../benchmarks/v6_hardware_matrix/run_matched_audit.py) was upgraded to force `backend="reference_ast"` explicitly on `reference_ast` runs, include `adaptive_auto`, and record all 6 sub-checks of `run_adversarial_checks` ([`adversarial_and_py312_parity_audit_v3.json`](../benchmarks/v6_hardware_matrix/results/adversarial_and_py312_parity_audit_v3.json)):

| Backend (`Forced` / `Auto`) | Optimizer | Diff Agree (`tol=1e-5`) | Zero-Grad | Extreme Grad | Convex Quad | Sandbox | `dim=5000` Scaling (`<100ms`) | Verdict Summary |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `reference_ast` | `adam`, `lion`, `rmsprop` | `0.0` (PASS) | PASS | PASS | PASS | PASS | `5.63 / 6.51 / 5.42 ms` (PASS) | `all_passed: true` |
| `pure_python` | `adam` | `0.0` (PASS) | PASS | PASS | PASS | PASS | **`128.073 ms` (FAIL)** | `math_sandbox: true`, `scaling_100ms: false` (never selected at `dim=5000`) |
| `pure_python` | `lion`, `rmsprop` | `0.0` (PASS) | PASS | PASS | PASS | PASS | `65.96 / 83.54 ms` (PASS) | `all_passed: true` |
| `compiled_numpy` | `adam`, `lion`, `rmsprop` | `0.0` (PASS) | PASS | PASS | PASS | PASS | `3.52 / 2.71 / 3.55 ms` (PASS) | `all_passed: true` |
| `native_c` | `adam`, `lion`, `rmsprop` | `2.2e-16 / 0 / 8.9e-16` (PASS) | PASS | PASS | PASS | PASS | `4.34 / 2.89 / 3.00 ms` (PASS) | `all_passed: true` |
| `adaptive_auto` | `adam`, `lion`, `rmsprop` | `0.0` (PASS) | PASS | PASS | PASS | PASS | `3.50 / 1.40 / 1.68 ms` (PASS) | `all_passed: true` |

### 7.5 Unresolved Numerical Limitations (Honest Disclosure)

- `native_c` uses ISO C99 sequential left-to-right accumulation in reductions for strict portability without `-ffast-math` or Python/NumPy C-API dependency. While single-step parity is within `<= 8.88e-16`, unstable/chaotic candidate rules at `lr * lambda_max >> 2` (such as `D1_ill_cond_quad` at `lr=0.1` yielding `0.655110` vs `0.655111`) can exhibit `~1e-6` multi-step divergence while preserving candidate structural hashes and baseline stability.

---

## 8. Final CI Gate Evidence, PR #17 Forensic Review & Public Beta Closure

### 8.1 Verified GitHub Actions CI Matrix (`476646ce8748d755a488723b4d760ea392862ed8`)

| Workflow | Event | Run ID | Overall | Verified Job Conclusions |
|---|---|---|---|---|
| **AMDE CI** | `pull_request` (PR #17) | [`47850970379`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47850970379) | **8/8 `success`** | `ubuntu-22.04` `3.10` (`146739238246`), `3.11` (`146739238042`), `3.12` (`146739238513`); `windows-2022` `3.10` (`146739238483`), `3.11` (`146739238339`), `3.12` (`146739238383`); Clean Wheel Smoke (`146739237470`); Notebook Smoke (`146739238107`) |
| **AMDE CI** | `push` (`research/amde-v6-public-beta`) | [`47850958038`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47850958038) | **8/8 `success`** | `ubuntu-22.04` `3.10` (`146739194651`), `3.11` (`146739194637`), `3.12` (`146739195303`); `windows-2022` `3.10` (`146739194106`), `3.11` (`146739194461`), `3.12` (`146739194509`); Clean Wheel Smoke (`146739194460`); Notebook Smoke (`146739193851`) |
| **Validate and Mirror Free Web Beta** | `pull_request` (PR #17) | [`47850970378`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47850970378) | **1/1 `success`** | `Verify Static PWA Assets, CSP, and Data Integrity` (`146739237543`) |

### Verified GitHub Actions CI Matrix (`f1624925ff80b410f6d77e586c191a7726584bd3`)

| Workflow | Event | Run ID | Overall | Verified Job Conclusions |
|---|---|---|---|---|
| **AMDE CI** | `pull_request` (PR #17) | [`47852893849`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47852893849) | **8/8 `success`** | `ubuntu-22.04` `3.10` (`146745978899`), `3.11` (`146745978613`), `3.12` (`146745978983`); `windows-2022` `3.10` (`146745978431`), `3.11` (`146745978696`), `3.12` (`146745978614`); Clean Wheel Smoke (`146745978602`); Notebook Smoke (`146745977984`) |
| **AMDE CI** | `push` (`research/amde-v6-public-beta`) | [`47852879452`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47852879452) | **8/8 `success`** | `ubuntu-22.04` `3.10` (`146745928267`), `3.11` (`146745930223`), `3.12` (`146745928478`); `windows-2022` `3.10` (`146745928288`), `3.11` (`146745928216`), `3.12` (`146745928562`); Clean Wheel Smoke (`146745927389`); Notebook Smoke (`146745928199`) |
| **Validate and Mirror Free Web Beta** | `pull_request` (PR #17) | [`47852893655`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/actions/runs/47852893655) | **1/1 `success`** | `Verify Static PWA Assets, CSP, and Data Integrity` (`146745978319`) |

### 8.2 PR #17 Forensic Review & Merge-Readiness Assessment

- **PR Scope & Cleanliness:** [`PR #17`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/pull/17) (`research/amde-v6-public-beta` -> `release-amde-automl`, `state=open`, `merged=false`, `mergeable=true`) matches the tested commit cleanly. Zero compiled `.so/.dll/.pyd` binaries or scratch test logs are tracked in Git.
- **Stable V5 & Campaign 2 Preservation:** `git diff` confirms zero modifications to stable v5 AutoML modules (`src/amde/` outside `src/amde/v6/` since `eeb0c641`), zero changes to `research/v6/artifacts/*`, and intact PWA assets in `web/`.
- **Evidence Consistency:** All tables across [`AMDE_V6_UNIVERSAL_HARDWARE_ARCHITECTURE.md`](./AMDE_V6_UNIVERSAL_HARDWARE_ARCHITECTURE.md), [`AMDE_V6_CROSS_HARDWARE_BENCHMARK_REPORT.md`](./AMDE_V6_CROSS_HARDWARE_BENCHMARK_REPORT.md), [`AMDE_V6_ADAPTIVE_DISPATCH_REPORT.md`](./AMDE_V6_ADAPTIVE_DISPATCH_REPORT.md), and this report match the four versioned JSON artifacts (`v1`, `v2` matched, `v2` dual-wheel, `v3` adversarial/Python 3.12).
- **Independent Local Qualification & Strict Manifest Audit (`f1624925`):** Re-executed on HEAD (`f1624925ff80b410f6d77e586c191a7726584bd3`) with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`: `scripts/run_full_test_suite.py` passed **463/463** unit tests (`failures=0, errors=0, skipped=2` — strictly Windows-only `tests.unit.test_amde2_job.WindowsJobObjectTests.test_job_object_grandchild_containment` & `test_job_object_lifecycle`, both passing on `windows-2022` CI) and **14/14** integration tests; `scripts/test_execute_notebook.py` passed 11/11 code cells; `scripts/v6/verify_web_pwa.py` passed 12 routes HTTP 200 (`67.2 KiB`); and isolated dual-wheel re-verification passed **3/3** (`twine check --strict`, isolated venv imports, `best_fitness = 0.655111`). Manifest verification via `scripts/verify_manifest.py` passed **863/863** entries (`SHA256SUMS.txt` does not hash itself); raw GNU `sha256sum --strict -c SHA256SUMS.txt` matched **861/863** raw-byte files, with the remaining **2** entries intentionally canonicalized by `scripts/generate_manifest.py`: `notebooks/AMDE_Real_World_Demo.ipynb` (deterministic `notebook_canonical_sha256` cell-source hash ignoring runtime cell metadata) and `research/v6/artifacts/exp1_ablation_raw.csv` (`.gitattributes` `binary` historical CRLF/LF artifact hashed LF-normalized in manifest and validated via normalized fallback in `verify_manifest.py`).
- **Merge Readiness:** **READY FOR HUMAN REVIEW** (PR #17 kept open and unmerged; no stable release published pending explicit user authorization).

### 8.3 Remaining Risks & Explicit Limitations

1. **Physical Cross-Hardware Coverage:** Physical ARM64 servers (`aarch64`), Apple Silicon (`darwin/arm64` + MPS), physical NVIDIA CUDA GPUs with CUDA-enabled PyTorch, and physical 16–32 core workstations remain untested locally and are covered only by simulation (`is_simulated=True`) plus CI Ubuntu/Windows x86-64 checks.
2. **Host Static Crossover Constants:** `SMALL_VEC_PY_CROSSOVER_DIM = 16` and `LARGE_VEC_NUMPY_CROSSOVER_DIM = 4096` are calibrated from Intel i7-8850H (`WSL2` 3C/6T) `ctypes_cdll` runs; optimal crossover points may vary on AVX-512, ARM64 Neoverse, or native CPython `_algir_native` builds.
3. **`native_c` Chaotic Amplification:** C99 sequential reduction guarantees `<= 8.88e-16` single-step agreement, not bit-for-bit NumPy `np.add.reduce` ordering on ill-conditioned `lr * lambda_max >> 2` chaotic candidate trajectories.
4. **Linux x86_64 Native Wheel Scope:** Isolated native C99 wheel verification (`amde_automl-6.0.0b1-py3-none-linux_x86_64.whl`, `_algir_core.so`) was performed on Linux x86_64 only; prebuilt native Windows/macOS wheels are not claimed beyond GitHub Actions CI source and pure/wheel smoke checks.

### 8.4 Public Beta Closure & Next Independent Research Milestone

- **Public Beta Status:** Performance, cross-OS CI correctness, and pure-Python/native packaging gates for **AMDE v6.0.0b1 Public Beta** are complete with zero unsupported claims of universal hardware qualification or algorithmic superiority.
- **Next Independent Research Milestone:** **Empirical Cross-Hardware Validation on Additional Physical Devices** — execute [`run_hardware_benchmark.py`](../benchmarks/v6_hardware_matrix/run_hardware_benchmark.py) and [`run_matched_audit.py`](../benchmarks/v6_hardware_matrix/run_matched_audit.py) directly on bare-metal ARM64 (`aarch64`), Apple Silicon MPS, discrete CUDA GPU workstations, and constrained Tier 0 hardware to calibrate per-architecture crossover thresholds and empirically benchmark `torch_gpu` vs CPU NumPy/C99.
