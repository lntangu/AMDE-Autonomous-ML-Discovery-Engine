# AMDE V7.0 Alpha — Independent Red-Team & Release Audit Report

**Audit Role:** Independent Technical Auditor (zero implementation authorship; zero source modifications; zero PR/branch/tag mutations)  
**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`  
**Pull Request Audited:** PR #21 (Draft, Open)  
**Audit Date:** 2026-12-10  

---

## 1. Exact Audited Commit & Provenance Reconciliation

All source inspection, clean-archive test execution, manifest verification, wheel/sdist builds, and live adversarial reproducers were performed against the exact Git tree of commit `1109cf81184489835daaae2819a337579a4b3b6c` (exported cleanly via `git archive 1109cf81184489835daaae2819a337579a4b3b6c` so local working-tree dirtiness could not contaminate evidence).

| Field | Independently Verified Value |
|---|---|
| **Current Local Branch** | `research/amde-v7-rust-native-acr` (tracking `origin/research/amde-v7-rust-native-acr`) |
| **Current Local `HEAD` SHA** | `1109cf81184489835daaae2819a337579a4b3b6c` (`fix(v7): stabilize discovery compute budget test envelope and update SHA256SUMS manifest`) |
| **PR #21 Head Branch & SHA** | `research/amde-v7-rust-native-acr` @ `1109cf81184489835daaae2819a337579a4b3b6c` (15 commits, 77 changed files, `+32,913 / -183`) |
| **PR #21 Base Branch & SHA** | `release-amde-automl` @ `7a56eec699f39df98411dfa1992f1a80899d0e91` (`merge-base` confirmed identical to `origin/release-amde-automl`) |
| **Immutable V6.0.0 Tag (`v6.0.0^{}`)** | `1d983e171d9c0ae370c55b45e099750871221e23` (untouched locally and on `origin`) |
| **Premature Local Tag `v7.0.0-alpha.1`** | Annotated tag `ef49c1c` -> `1109cf81184489835daaae2819a337579a4b3b6c` (local only; NOT on `origin`; message: `"AMDE V7.0 Alpha release tag - verified by forensic audit"`) |
| **GitHub Actions Check-Runs on `1109cf8`** | `29/29` completed with `conclusion=success` (`AMDE CI` push+PR, `AMDE V7 Rust & CUDA-Free ACR CI` push+PR, `Cloudflare Pages`) — **with severe CI test-omission gaps documented in Section 4** |

### Stale Metadata & Working-Tree Discrepancies Detected

1. **PR #21 Description Is Stale & Factually Inaccurate:**
   - Claims `**HEAD SHA:** ff4c195cfce259bd927935ac8b1d16d0d1ae02ce` (5 commits behind `1109cf8`).
   - Claims `SHA256SUMS.txt 1171/1171 PASS` (`1109cf8` has `1198` entries).
   - Claims `pyproject.toml (6.0.0) ... remain completely untouched` — **FALSE**: `git diff 7a56eec..1109cf8 -- pyproject.toml` shows `+6/-2` lines modified, plus 8 core V6 runtime files modified under `src/amde/`.
   - Cites GitHub Actions run IDs from `ff4c195`, not `1109cf8`.
2. **In-Repo Audit Documents Do Not Match `HEAD` (`1109cf8`):**
   - `docs/v7/OMEGA_SKEPTICAL_AUDIT_AND_FINAL_REPORT.md:4-5,31,83,97` and `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md:5-6,176` reference `*(local forensic reconciliation commit)*` (`627ecbd`), claim post-`ff4c195` commits were `"Never pushed"`, claim external GitHub Actions CI has not run, and assert `"AMDE 7.0 is not released, tagged, or published to PyPI"` — contradicting pushed `origin/research/amde-v7-rust-native-acr` @ `1109cf8`, live 29/29 check-runs on `1109cf8`, and local tag `v7.0.0-alpha.1` (`ef49c1c`).
3. **Dirty Local Index Reverting `HEAD` (`1109cf8` -> `627ecbd`):**
   - `git status -sb` shows `M  SHA256SUMS.txt` and `M  tests/unit/test_v7_discovery_and_packaging.py` staged in the index with the exact reverse diff of `1109cf8` (matching `627ecbd`), likely caused by multi-worktree drift (`quick-canyon` worktree at `1109cf8`).
   - Additionally, `PERSISTENT_DEADLINE_TEST_RESULTS.json` is mutated in place whenever `tests/integration/test_amde2_runtime.py:371` runs.

---

## 2. Executive Verdict

> **VERDICT: `FAIL — NOT READY FOR ALPHA RELEASE REVIEW`**

**Justification:** Commit `1109cf81184489835daaae2819a337579a4b3b6c` contains **3 CRITICAL** and **7 HIGH** confirmed, reproducible defects that directly block Alpha qualification:
- **Release governance violation (CRITICAL):** PR #21 targets the V6 stable branch (`release-amde-automl`), modifies 8 core V6 runtime files and `pyproject.toml`, and packages experimental `amde.v7` (`7.0.0.dev0`) inside a `6.0.0` `Production/Stable` wheel while 5+ conflicting version strings and a premature local tag (`v7.0.0-alpha.1`) exist.
- **Memory safety / UB in C99 native extension (CRITICAL):** `algir_core.c` dereferences uninitialized stack pointers in `vec_regs` on out-of-range registers, and `algir_kernel.c` omits PEP 3118 `PyBUF_FORMAT`, dtype/endianness, stride, alignment/divisibility, overflow, and output-overlap checks.
- **Invalid performance methodology on headline GPU claim (CRITICAL):** The headline **135.01x** Windows Quadro P2000 speedup (`windows_physical_gpu_acr_bench.json`) compares GPU against a crippled 1-thread un-SIMD un-warmed scalar Rust loop (`3,354.58 ms`), whereas AMDE's own 6-thread AVX2+FMA CPU runtime (`run_adam_partition_f32`) executes the identical workload on the identical machine in **`65.73–66.95 ms`** (`windows_concurrent_cpu_gpu_bench.json`). The true GPU speedup over AMDE's Rust CPU runtime is **`~5.4x`**, not `135.01x` (~25x inflation).
- **Unresolved correctness, safety, CI, and scientific defects (HIGH):** Live Rust panics in `NativeTaskSpec` (relying on `catch_unwind` instead of upfront validation); broken scikit-learn `set_params`/aliasing, `n_features_in_` post-OHE mismatch, missing continuous-target guard, and `TabularPreprocessor` silent shape corruption; CI workflows that never execute `test_v7_zero_copy_and_simd.py` or `test_v7_concurrent_acr.py` against a compiled Rust wheel; and development-exposed `OOD1..OOD8` vs underpowered (`n=5`), asymmetrically validated `C1..C8` confirmatory statistics where zero-prior `V7_Omega` trails `Optuna_TPE_Parametric`, `adam`, and Protocol-A median `Random`.

---

## 3. Findings by Severity

All findings below are **confirmed defects** verified directly in source code, benchmark artifacts, or executed reproducers unless explicitly labeled `[THEORETICAL CONCERN]`.

### CRITICAL (3 Findings — All Block Alpha)

#### CRIT-01: PR #21 Targets V6 Stable Branch (`release-amde-automl`) & Ships Experimental V7 Inside Version `6.0.0`
- **File / Line:** `pyproject.toml:6-8,36,81-86`; `src/amde/v7/__init__.py:37`; `rust/crates/amde_py/pyproject.toml:6-7`; PR #21 metadata (`base: release-amde-automl @ 7a56eec`)
- **Evidence:**
  - PR #21 targets `release-amde-automl` (the V6 stable release branch) with 77 changed files including `pyproject.toml` and 8 core V6 runtime files (`src/amde/__init__.py`, `engine.py`, `wrapper.py`, `evaluation/pipeline.py`, `evaluation/sealed.py`, `ledger/__init__.py`, `ledger/event_ledger.py`, `validation/split.py`).
  - Building a wheel from `1109cf8` produces `amde_automl-6.0.0-py3-none-any.whl` marked `Development Status :: 5 - Production/Stable` (`version = "6.0.0"`) while bundling all 12 experimental `amde/v7/*.py` files (`amde.v7.__version__ == "7.0.0.dev0"`).
  - Five conflicting version strings coexist across the tree: `1.3.0` (`amde doctor` banner), `6.0.0b1` (local editable metadata), `6.0.0` (`pyproject.toml` / `amde.__version__`), `0.7.0.dev0` (`amde-v7-native`), `7.0.0.dev0` (`amde.v7.__version__`), plus premature local tag `v7.0.0-alpha.1` (`ef49c1c`).
- **Reproduction:** Inspect PR #21 base ref (`release-amde-automl`), run `python3 -m build` on `1109cf8`, inspect `METADATA` and archive members (`amde/v7/*.py` inside `amde_automl-6.0.0-py3-none-any.whl`).
- **Impact:** Merging PR #21 would contaminate the V6.0.0 stable release branch and violate PEP 440 / SemVer immutability by shipping unversioned experimental V7 and refactored V6 code under `6.0.0`.
- **Recommended Correction:** Retarget PR #21 to a dedicated V7 integration/alpha branch (e.g., `release/amde-v7-alpha`), delete the premature local `v7.0.0-alpha.1` tag until remediation passes, unify PEP 440 pre-release versioning (`7.0.0a1` across `pyproject.toml`, `amde.__version__`, `amde.v7.__version__`, and `amde-v7-native`), and change classifier to `Development Status :: 3 - Alpha`.
- **Blocks Alpha Qualification:** **YES**

#### CRIT-02: C99 Native Extension Memory-Safety Defects — Uninitialized Register Pointers & Missing PEP 3118 Validation
- **File / Line:** `src/amde/v6/_native/algir_kernel.c:52-74,90-101`; `src/amde/v6/_native/algir_core.c:105-116,153,286,421-425,458-494,517,521,527`
- **Evidence:**
  1. `algir_core.c:480-494`: `double *vec_regs[MAX_TOTAL_REGS];` leaves slots `6..9` (`REG_T..REG_XN`) and `n_regs..95` **completely uninitialized** on the stack. `amde_exec_slice` (`L105, L114, L153, L286`) validates `< MAX_TOTAL_REGS` (`96`), **not** `< n_regs` and **never** checks `vec_regs[r] != NULL`. `amde_assign_output_reg` (`L421, L517, L521, L527`) does not bounds-check `m_reg`/`v_reg`/`d_reg` at all. Any bytecode referencing register `6..9` or `>= n_regs` as a vector dereferences stack garbage (immediate segfault / arbitrary memory corruption).
  2. `algir_kernel.c:52-62`: All 11 buffers are acquired with `PyBUF_SIMPLE` / `PyBUF_WRITABLE` — no `PyBUF_STRIDES | PyBUF_FORMAT`, no `itemsize == sizeof(double)`, no `format == "d"` / native-endianness check, no `ndim == 1` or contiguity check. Passing `float32`, `int32`, or big-endian `>f8` buffers silently reinterprets raw bytes as native `double`.
  3. `algir_kernel.c:64-73`: `dim = g_buf.len / sizeof(double)` never checks `g_buf.len % sizeof(double) == 0`; `n_m + n_v + n_d` and `total_instrs * sizeof(AlgInstr)` are unchecked signed `Py_ssize_t` arithmetic (negative counts can cancel out); no non-overlapping output buffer check (passing identical writable buffers for `ox`/`om`/`ov`/`od` or aliasing `x` with `om` corrupts state and invokes UB via `memcpy` in `L422`).
  4. `algir_core.c:458,462,471`: Does not reject negative `n_m`/`n_v`/`n_d`, `NULL` pointers, or `(int64_t)n_scratch * dim * sizeof(double)` overflow before `malloc`.
- **Reproduction:** Compile `algir_kernel.c` and invoke `step_compiled` with (a) `np.zeros(16, dtype=np.float32)` (silently accepted as 8 `double`s), (b) an instruction with `out_is_vec=1, a_reg=6` (dereferences uninitialized `vec_regs[6]`), or (c) `n_m=-1, n_v=1, n_d=0`.
- **Impact:** Process crash (SIGSEGV), silent data corruption, or out-of-bounds read/write across the CPython FFI boundary whenever C99 acceleration is built.
- **Recommended Correction:** Enforce PEP 3118 `PyBUF_STRIDES | PyBUF_FORMAT` (+ `PyBUF_WRITABLE` for outputs), strict host-endian `double` format and unit-stride 1D checks, overflow-checked arithmetic, non-overlapping output span checks, zero-initialized `vec_regs[MAX_TOTAL_REGS] = {0}`, `n_regs` bounds and non-NULL pointer checks in `algir_core.c`, and exact-once reverse `PyBuffer_Release` cleanup.
- **Blocks Alpha Qualification:** **YES**

#### CRIT-03: Headline Windows Quadro P2000 `135.01x` GPU Speedup Uses Invalid Crippled CPU Baseline (~25x Inflation)
- **File / Line:** `rust/crates/amde_acr/src/lib.rs:416-457`; `reports/v7/windows_physical_gpu_acr_bench.json`; `reports/v7/windows_concurrent_cpu_gpu_bench.json`; `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md:27-30,98`; PR #21 body
- **Evidence:**
  - `run_gpu_benchmark` (`amde_acr/src/lib.rs:417-435`) times a **single-threaded, scalar (no AVX2/FMA SIMD, no Rayon), un-warmed** CPU loop that also includes `vec![0.0f32; 2_097_152]` heap allocation inside `Instant::now()` and runs **only 1 trial**: `cpu_f32_ms = 3,354.58 ms` (`Quadro P2000 DX12 = 24.85 ms` -> reported **`135.01x`**; `Intel UHD 630 DX12 = 37.71 ms` -> reported **`89.75x`**).
  - On the **exact same machine (Intel i7-8850H + Quadro P2000)** and **exact same workload (`2,097,152` elements × `60` steps, `f32` Adam)** in `reports/v7/windows_concurrent_cpu_gpu_bench.json`, AMDE's own 6-thread AVX2+FMA CPU implementation (`run_adam_partition_f32`) executes in **`65.73–66.95 ms`** — **50x faster** than the crippled `3,354.58 ms` scalar loop!
  - Against AMDE's actual optimized Rust CPU runtime, Quadro P2000 DX12 (`11.08–12.89 ms`) achieves **`~5.4x`**, NOT `135.01x` (and Intel UHD 630 DX12 `25.03–26.25 ms` achieves **`~2.6x–3.0x`**, NOT `89.75x`).
  - Even `Microsoft Basic Render Driver` (CPU software rasterizer) measured `266.79 ms` (`12.57x` faster than the crippled `cpu_f32_ms` loop!).
  - Furthermore, `amde_acr/src/lib.rs:437-457` labels a **single-threaded scalar `f64` loop** as `cpu_f64_simd_ms` (`3,680.86 ms`), falsely implying SIMD execution.
- **Reproduction:** Compare `benchmarks` (`elements=2097152, steps=60`) in `reports/v7/windows_physical_gpu_acr_bench.json` (`cpu_f32_ms: 3354.58`) directly against `concurrent_benchmarks` (`elements=2097152, steps=60`) in `reports/v7/windows_concurrent_cpu_gpu_bench.json` (`cpu_only_ms: 65.73–66.95`).
- **Impact:** Publicly misrepresents GPU acceleration by ~25x–30x on the flagship hardware claim in PR #21 and `AMDE_V7_ARCHITECTURE_AND_RESULTS.md`.
- **Recommended Correction:** Replace the crippled scalar loop in `run_gpu_benchmark` with warmed multi-trial (`n >= 10`) `run_adam_partition_f32` (Rayon + AVX2/FMA) and report median + IQR + 95% bootstrap CI; rename `cpu_f64_simd_ms` or actually run SIMD; retract the `135.01x`/`89.75x` figures from PR #21 and docs.
- **Blocks Alpha Qualification:** **YES**

---

### HIGH (7 Findings — All Block Alpha)

#### HIGH-01: Rust `NativeTaskSpec` Panics on Malformed Inputs & Abuses `catch_unwind` as Input Validation
- **File / Line:** `rust/crates/amde_algir/src/lib.rs:1879-2051,2067,2101,2401,2572-2594,287,313-315`; `rust/crates/amde_acr/src/lib.rs:262,331-380,629-632`; `rust/crates/amde_py/src/lib.rs:24-32,140-183`
- **Evidence:**
  - Live reproducers executed against installed `_amde_v7_native` (`0.7.0.dev0`) triggered **4 distinct Rust panics**:
    1. `Quadratic` (`dim=10, hess_row_major=[1.0]`): panicked at `crates/amde_algir/src/lib.rs:2067:42: range end index 10 out of range for slice of length 1`.
    2. `Rosenbrock` (`dim=10, init_x=[0.0]`): panicked at `crates/amde_algir/src/lib.rs:2101:26: index out of bounds: the len is 1 but the index is 1`.
    3. `SklearnMlp2Layer` (`batch_indices=[999, 999]`): panicked at `crates/amde_algir/src/lib.rs:2401:34: range start index 1998 out of range for slice of length 2`.
    4. `acr_gpu_benchmark_json(None, 0, 10)`: panicked inside `wgpu_core.rs:1187:26` (`Binding size 0 of Buffer with 'x_init' label is less than minimum 4`).
  - None of the 11 `NativeTaskSpec` variants implement `.validate()` or checked shape arithmetic (`dim.checked_mul(dim)`, etc.). `guard_panic` (`catch_unwind`) masks validation bugs as generic `RuntimeError: Native Rust kernel caught panic safely` while dumping panic backtraces to stderr.
  - `CompiledProgram::from_code_bytes` (`L287`) performs unchecked `n_m + n_v + n_d` (overflowable) and silently coerces negative `a_reg`/`b_reg`/`c_reg` to `0` (`L313-315`) instead of rejecting malformed bytecode.
  - `run_gpu_benchmark` (`amde_acr/src/lib.rs:262`) does NOT filter software adapters (`llvmpipe`/`Microsoft Basic Render Driver`) when `adapter_index=None` (so on WSL2 it benchmarks `llvmpipe`!), and does not guard `elements > 65535 * 256` against `wgpu` workgroup-count panic.
  - `NativeAlgirProgram::new` and `NativeAlgirProgram::step_bytearray_into` (`amde_py/src/lib.rs:140,167`) are NOT wrapped in `guard_panic`, and `step_bytearray_into` holds the Python GIL continuously (contradicting `amde_py/src/lib.rs:3` docstring).
- **Recommended Correction:** Add `NativeTaskSpec::validate(&self) -> Result<(), NativeTaskError>` with upfront checked arithmetic and slice/index bounds checks mapped to `PyValueError`/`PyOverflowError`/`PyNotImplementedError`; validate `elements > 0` and workgroup limits plus software-adapter filtering in `amde_acr`; reject negative register indices and checked-add instruction counts in `CompiledProgram::from_code_bytes`.
- **Blocks Alpha Qualification:** **YES**

#### HIGH-02: `AMDEClassifier` & `AMDERegressor` Violate Scikit-Learn API & Duplicate-Isolation Contracts
- **File / Line:** `src/amde/wrapper.py:476-480,576-583,642,1281-1285,1328-1331,1343-1346,1362-1366,1403`
- **Evidence (all live-reproduced on `1109cf8`):**
  1. **Init mutation & broken `set_params()` alias sync:** `AMDEClassifier.__init__` (`L477, L480`) overwrites `self.time_budget` and `self.seed` from `time_budget_s`/`random_state`. Calling `est = cls(time_budget=10, seed=1); est.set_params(time_budget_s=25, random_state=99)` on **either** `AMDEClassifier` or `AMDERegressor` leaves `time_budget=10, time_budget_s=25, seed=1, random_state=99` — and `fit()` (`L582-583, L1344-1346`) **silently ignores** the updated `time_budget_s=25` and `random_state=99`!
  2. **Post-OHE `n_features_in_` corruption:** Both `AMDEClassifier.fit()` (`L642`) and `AMDERegressor.fit()` (`L1403`) set `self.n_features_in_ = X_train.shape[1]` AFTER one-hot encoding. Live reproducer on a 2-column mixed DataFrame (`num`, `cat` with 4 categories) yielded `len(feature_names_in_) = 2` while `n_features_in_ = 5`, violating scikit-learn's `n_features_in_ == X.shape[1]` contract.
  3. **Missing continuous-target guard on `AMDEClassifier`:** `AMDEClassifier.fit()` (`L576-580`) passes raw `y` straight to `LabelEncoder` without `sklearn.utils.multiclass.type_of_target`. Live reproducer confirmed `AMDEClassifier` silently fits on repeated continuous float targets (`classes_ = [0.15, 0.45, 0.85]`) instead of raising `ValueError`.
  4. **Holdout duplicate leakage in `AMDERegressor`:** `AMDERegressor.fit()` (`L1363-1365`) uses plain `train_test_split` for `holdout_size > 0` instead of duplicate-aware group splitting, leaking exact duplicate rows between dev and holdout.
  5. **Expired-deadline schema divergence:** `AMDERegressor.fit()` (`L1328-1331`) raises `TimeoutError` without setting `self.budget_ledger_`, breaking parity with `AMDEClassifier.fit()` (`L542-562`).
- **Recommended Correction:** Store `__init__` params verbatim on both estimators; synchronize alias pairs cleanly inside `set_params()`; set `n_features_in_` to input feature count (storing encoded dimension separately as `n_encoded_features_`); enforce `type_of_target` discrete check in `AMDEClassifier.fit()`; use duplicate-aware splitting for `AMDERegressor` holdout; populate `budget_ledger_` on expired deadline.
- **Blocks Alpha Qualification:** **YES**

#### HIGH-03: `TabularPreprocessor` Silently Corrupts Output Shape on Categorical DataFrame -> `ndarray` Transform
- **File / Line:** `src/amde/preprocessing/tabular.py:426-434,507-541`
- **Evidence (live-reproduced on `1109cf8`):**
  1. Fit on a 2-column categorical-only DataFrame (`n_features_in_=2, n_features_out_=4`), then call `.transform(np.array([[1.0], [2.0]]))`: because `self.imputer_` is `None` (`L531`), all schema and feature-count checks are bypassed and `.transform()` **silently returns shape `(2, 1)`** instead of raising `ValueError`!
  2. Fit on a mixed DataFrame (`num`, `cat`), then call `.transform(np.array([[1.5, 2.5]]))`: crashes inside `SimpleImputer` with cryptic `ValueError: X has 2 features, but SimpleImputer is expecting 1 features as input`.
  3. `_transform_dataframe` (`L426-431`) silently fills missing fit-time DataFrame columns with all-NaN series instead of rejecting mismatched schemas.
- **Recommended Correction:** In `transform()`, explicitly reject raw numeric `ndarray` inputs when `self.categorical_columns_` is non-empty, validate `arr.ndim == 2` and `arr.shape[1] == self.n_features_in_` upfront, and validate missing required columns in `_transform_dataframe`.
- **Blocks Alpha Qualification:** **YES**

#### HIGH-04: Cross-OS Native CI Never Executes 4 of 7 V7 Test Modules Against Compiled Rust Wheels
- **File / Line:** `.github/workflows/v7-rust-acr.yml:60-63`; `.github/workflows/ci.yml:31-35`
- **Evidence:**
  - `v7-rust-acr.yml` builds and installs `amde_v7_native-*.whl` on `ubuntu-latest`, `windows-latest`, and `macos-latest`, then runs ONLY 3 test modules: `test_v7_rust_parity`, `test_v7_acr_and_cuda_free`, `test_v7_discovery_and_packaging`.
  - It **omits**: `test_v7_zero_copy_and_simd.py`, `test_v7_concurrent_acr.py`, `test_v7_omega_tracks.py`, and `test_v7_confirmatory_suite.py`!
  - Meanwhile, `ci.yml` (`AMDE CI`) runs all 538 unit tests **without building `_amde_v7_native`**, so `test_v7_zero_copy_and_simd.py` skips `test_zero_copy_rejects_aliased_or_mismatched_bytearrays`, runs `step_into` only on pure-Python fallback, and `test_v7_rust_parity.py` compares fallback against fallback!
  - Consequently, `NativeAlgirProgram.step_bytearray_into` and ARM64 NEON SIMD paths have **NEVER been tested in GitHub Actions CI on macOS, Windows, or Linux**.
- **Recommended Correction:** Add all 7 `tests.unit.test_v7_*` modules to `v7-rust-acr.yml` and assert `NATIVE_AVAILABLE is True` inside the native CI job so silent fallback cannot mask wheel failures.
- **Blocks Alpha Qualification:** **YES**

#### HIGH-05: Missing `amde-v7` Entry Point, Unpackaged `config/default.json` & `rust/` in Sdist/Wheel, Broken Clean-Install CLI
- **File / Line:** `pyproject.toml:81-94`; `src/amde/v7/cli.py:14`; `src/amde/cli.py:36,169`; `src/amde/runtime/amde2.py:2426`
- **Evidence (verified on clean wheel/sdist build from `1109cf8`):**
  - `amde-v7` is absent from `[project.scripts]` (`pyproject.toml:81-86`), even though `src/amde/v7/cli.py:14` declares `prog="amde-v7"`.
  - `amde_automl-6.0.0-py3-none-any.whl` and `amde_automl-6.0.0.tar.gz` omit `config/default.json` (`has config/default.json: False`). Clean-installed `amde --root /tmp/amde_nonexistent_root doctor --device cpu` exits `2` (`error: config file not found: /tmp/amde_nonexistent_root/config/default.json`).
  - `amde_automl-6.0.0.tar.gz` omits `rust/` (`has rust/Cargo.toml: False`), and `amde-v7-native` is not referenced in `[project.optional-dependencies]`.
  - `python -m amde.runtime.amde2 --help` prints empty stdout and exits `0` because `src/amde/runtime/amde2.py` lacks `if __name__ == "__main__": raise SystemExit(main())`.
  - `src/amde/cli.py:169` prints stale banner `AMDE 1.3.0`.
- **Recommended Correction:** Register `amde-v7 = "amde.v7.cli:main"` in `[project.scripts]`, package default config inside `src/amde/` via `importlib.resources`, add `if __name__ == "__main__"` to `amde2.py`, fix `cli.py` version banner to use `amde.__version__`, and define clean distribution strategy for `amde-v7-native`.
- **Blocks Alpha Qualification:** **YES**

#### HIGH-06: Scientific Validity Gaps — Exposed `OOD1..OOD8` Overfitting, Underpowered `n=5` `C1..C8`, & Asymmetric Validation Selection
- **File / Line:** `scripts/v7/run_v7_omega_confirmatory.py:163,215-285,316-360`; `scripts/v7/run_v7_benchmarks.py:402-450`; `reports/v7/discovery_benchmark_final.json`; `reports/v7/omega_confirmatory_v1.json`; `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md:35-43,116-137`
- **Evidence:**
  1. **Holdout overfitting confirmed empirically:** Rounds 1–5 iteratively tuned MDL penalties, mutation operators, and selection against `OOD1..OOD8`. On exposed `OOD1..OOD8`, `AMDE_V7_Compute` scored `0.8318` vs `adam` `0.7999` (`+0.0319`), but on pristine `C1..C8` (`omega_confirmatory_v1.json`), `V7_Omega_Compute` scored `0.6905` vs `adam` `0.7213` (`-0.0308`) — a **`-0.0627` reversal** relative to `adam`! Yet `AMDE_V7_ARCHITECTURE_AND_RESULTS.md:35-42,116-137` and PR #21 still showcase Round 5 (`OOD1..OOD8`) as **"Final Confirmatory Protocol A & B Tables"** with `SIGNIFICANT_WIN` badges.
  2. **Mathematically underpowered confirmatory design (`n = 5`):** With 5 seeds and $m = 5$ Holm-Bonferroni comparisons, the minimum possible two-sided exact sign-flip $p$-value is $p_{\text{raw}} \ge 2/2^5 = 0.0625$, forcing $p_{\text{Holm}} \ge 0.3125$ — **mathematically incapable of ever reaching $\alpha = 0.05$**!
  3. **Asymmetric validation selector (`run_v7_omega_confirmatory.py:218,239` vs `251,261,271,281`):** `V7_Omega` and `V7_Baseline` select among top-3 validation candidates using `use_stability=True` (with MDL complexity penalty), while `AMDE_V6_Full`, `Random`, `RegEvo_LionStyle`, and `Optuna_TPE_Parametric` are forced to `use_stability=False`!
  4. **Protocol A median losses on `C1..C8`:** Under matched 60 evals, `V7_Omega` median (`0.6931`) trails `Random` (`0.7052`, W/L/T `1/3/1`), `AMDE_V6_Full` (`0.7025`, `2/2/1`), `RegEvo` (`0.6959`, `2/3/0`), `Optuna_TPE_Parametric` (`0.7143`, `0/5/0`), and `adam` (`0.7213`).
  5. **Protocol B conflates Rust speed with search intelligence:** `AMDE_V6_Full` (`10.6` evals) and `Random` (`9.6` evals) run pure Python while `V7` runs Rust (`495` evals), stalling baselines inside warmup (`0.602201` identical scores).
- **Recommended Correction:** Relabel Round 5 `OOD1..OOD8` tables strictly as "Development-Exposed Ablation (Non-Confirmatory)"; enforce identical validation selector across all competitors; run a properly powered (`n >= 12` independent task clusters/seeds per Holm floor) confirmatory study with matched-evaluator baselines before claiming discovery superiority.
- **Blocks Alpha Qualification:** **YES** (for any scientific superiority claim; must be qualified/corrected before Alpha review)

#### HIGH-07: PR #21 Description, In-Repo Audit Docs, and Local Working Tree Are Out of Sync with `HEAD` (`1109cf8`)
- **File / Line:** PR #21 body; `docs/v7/OMEGA_SKEPTICAL_AUDIT_AND_FINAL_REPORT.md:4-5,31,83,97`; `docs/v7/AMDE_V7_ARCHITECTURE_AND_RESULTS.md:5-6,176`; `reports/v7/polyglot_and_scaling_benchmark.json:50-54`
- **Evidence:**
  - PR #21 cites stale commit `ff4c195`, stale manifest count `1171/1171`, and falsely asserts `pyproject.toml` is untouched.
  - `OMEGA_SKEPTICAL_AUDIT_AND_FINAL_REPORT.md` and `AMDE_V7_ARCHITECTURE_AND_RESULTS.md` refer to an unnamed `"local forensic reconciliation commit"` and claim commits were never pushed/tagged, contradicting `1109cf8` and tag `v7.0.0-alpha.1`.
  - `reports/v7/polyglot_and_scaling_benchmark.json:50-54` (`scripts/v7/benchmark_polyglot_and_scaling.py:382-389`) records `"compiled_with_clang": false` (C++17 never compiled and has zero timing rows) yet sets `"decision": "BENCHMARKED_OPTIONAL_NOT_SHIPPED"` with `"rationale": "Benchmarked cleanly against Rust AVX2+FMA and portable C99..."` — a factual contradiction in a committed benchmark artifact.
- **Recommended Correction:** Reconcile PR #21 description and all V7 docs to the exact final commit SHA, fix the hardcoded C++17 rationale when `cpp_so is None`, and restore clean local index state.
- **Blocks Alpha Qualification:** **YES**

---

### MEDIUM (5 Findings)

#### MED-01: `538/538` Test Claim Is Incomplete & Masks Skips, Omitted Integration Tests, and Weakened Assertions
- **File / Line:** `scripts/run_unit_tests.py`; `scripts/run_integration_tests.py:18-34`; `tests/unit/test_v7_discovery_and_packaging.py:45-48`
- **Evidence:**
  - `538` counts ONLY `tests/unit` (`pytest --collect-only` collects **566** Python tests: 538 unit + 22 integration + 6 others; plus 8 Rust tests).
  - On Linux, **3 of the 538 unit tests are SKIPPED** (2 Windows Job Object tests + `test_adversarial_checks_parity_on_native_c` because the C99 library isn't built) — so "538/538 passed" is inaccurate (at most 535 pass + 3 skip in-repo).
  - `scripts/run_integration_tests.py` runs only **15 of 22** integration tests.
  - Commit `1109cf8` loosened `test_compute_budget_requires_positive_time_and_respects_envelope` (`test_v7_discovery_and_packaging.py:45-48`) from `time_budget_s=0.5, elapsed_s <= 2.0` to `time_budget_s=2.0, elapsed_s <= 8.0` (allowing a 4x budget overrun!).
- **Recommended Correction:** Report exact `passed / skipped / failed` counts across unit, integration, and Rust suites; tighten compute-budget test envelope; align `run_integration_tests.py` with all integration tests or document exclusions.
- **Blocks Alpha Qualification:** No (fix strongly recommended before release review)

#### MED-02: `tests/integration/test_amde2_runtime.py` Mutates Tracked Repo File `PERSISTENT_DEADLINE_TEST_RESULTS.json`
- **File / Line:** `tests/integration/test_amde2_runtime.py:370-371`
- **Evidence:** Running `unittest discover` on `tests/` overwrites `ROOT / "PERSISTENT_DEADLINE_TEST_RESULTS.json"` with new PIDs and UTC timestamps, dirtying `git status` and breaking `SHA256SUMS.txt` verification.
- **Recommended Correction:** Write test outputs exclusively to `tempfile.TemporaryDirectory()`.
- **Blocks Alpha Qualification:** No

#### MED-03: `test_v7_zero_copy_and_simd.py` Leaks Thread-Pool Env Vars; `test_campaign.py` & `test_provenance_integrity.py` Fail Outside Git / Under `<4 GB` `/tmp`
- **File / Line:** `tests/unit/test_v7_zero_copy_and_simd.py:110-124`; `tests/unit/test_campaign.py:135,162`; `tests/unit/test_provenance_integrity.py:60`
- **Evidence:**
  - `test_nested_parallelism_policy_bounds_product` mutates 7 env vars (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `LOKY_MAX_CPU_COUNT`, `RAYON_NUM_THREADS`) via `configure_nested_parallelism(..., apply_env=True)` and restores ONLY `OMP_NUM_THREADS` in `finally:`.
  - Running `tests/unit` in a clean `git archive` export under `/tmp` (`tmpfs` with 3.9 GB free) produced **3 failures**: 2 in `test_campaign.py` (paused by global `<4 GB` disk-free reserve check even for unit tempdirs) and 1 in `test_provenance_integrity.py:60` (`assertNotEqual(env["git"]["branch"], "unknown")` fails outside `.git`).
- **Recommended Correction:** Save/restore all 7 env vars in `test_v7_zero_copy_and_simd.py`; mock or override disk-reserve threshold in unit tests; skip or guard git-branch assertion when not in a `.git` checkout.
- **Blocks Alpha Qualification:** No

#### MED-04: `ZeroCopyStepBuffers` / `NativeAlgirRunner` Is Unused Dead Code in Production V7 Engine & Silently Falls Back to Copy on Misalignment
- **File / Line:** `rust/crates/amde_py/src/lib.rs:252-327`; `src/amde/v7/native.py:48-137`
- **Evidence:**
  - `grep` across `src/amde/v7/` confirms `ZeroCopyStepBuffers`, `NativeAlgirRunner`, and `step_bytearray_into` are **never called** by `AMDEV7DiscoveryEngine` (`discovery.py`) or `AMDEComputeRuntime` (`runtime.py`) — they exist only in `native.py`, unit tests, and `benchmark_polyglot_and_scaling.py`.
  - Passing a `PyByteArray` whose `ob_start` is unaligned (reproduced live via `ba = bytearray(129); del ba[:1]`) silently triggers 10-buffer `copy_bytes_to_f64` fallback with zero telemetry or warning.
- **Recommended Correction:** Either integrate `NativeAlgirRunner` into production single-step stepping or document it explicitly as an experimental low-level API; expose an alignment/zero-copy counter or boolean return flag.
- **Blocks Alpha Qualification:** No

#### MED-05: `create_sealed_holdout()` Omits `task_type` / `metric` Parameters
- **File / Line:** `src/amde/evaluation/sealed.py:114-122`; `tests/unit/test_ledger_and_holdout_governance.py:87-88`
- **Evidence:** `SealedHoldoutTest.__init__` added `task_type: str = "classification"`, but factory `create_sealed_holdout()` was never updated, forcing `test_ledger_and_holdout_governance.py:88` to monkey-patch private `holdout._pipeline = StandardEvaluationPipeline(metric="r2", task_type="regression")`.
- **Recommended Correction:** Add `task_type: str = "classification"` and `metric: Optional[str] = None` parameters to `create_sealed_holdout()` and `SealedHoldoutTest.__init__`.
- **Blocks Alpha Qualification:** No

---

### LOW (2 Findings)

#### LOW-01: `amde_py` Docstring Overstates GIL Release
- **File / Line:** `rust/crates/amde_py/src/lib.rs:3,211`
- **Evidence:** Module doc claims `"Releases the Python GIL via py.detach on all native compute paths"`, while `NativeAlgirProgram::step_bytearray_into` holds the GIL continuously across raw `PyByteArray` slice borrows.
- **Recommended Correction:** Qualify docstring to note that `step_bytearray_into` holds the GIL to guarantee `PyByteArray` slice immutability/non-resizing.
- **Blocks Alpha Qualification:** No

#### LOW-02: `[THEORETICAL CONCERN]` Unverified Silicon Paths (`AVX-512F`, `AArch64 NEON`, `macOS Metal`)
- **File / Line:** `rust/crates/amde_algir/src/lib.rs:740-1185`; `rust/crates/amde_acr/src/lib.rs:208-235`
- **Evidence:** `AVX-512F` (`avx512_kernels`), `AArch64 NEON` (`neon_kernels`), and `macOS Metal` GPU compute have never been executed on physical target hardware in this audit (and `test_v7_zero_copy_and_simd.py` was omitted from `macos-latest` CI).
- **Recommended Correction:** Include `test_v7_zero_copy_and_simd.py` in `macos-latest` CI (verifying Apple Silicon NEON) and keep `AVX-512F` explicitly labeled `UNVERIFIED_ON_SILICON` until tested on an AVX-512 runner.
- **Blocks Alpha Qualification:** No (once properly qualified and CI-wired for NEON)

---

## 4. Test-Quality Audit

### Exact Test Discovery & Execution on Clean `1109cf8`

| Suite / Command | Collected / Discovered | Independent Audit Execution Result (`1109cf8`, Python 3.14.4, `_amde_v7_native` installed, C99 `_algir_native` NOT built) |
|---|---|---|
| `pytest --collect-only` (full repo) | **566** (`538` unit + `22` integration + `6` other) | Not run as single suite by implementation agent |
| `unittest discover -s tests/unit` (clean `git archive 1109cf8`) | **538** | `531` passed, **`3` failed** (env-coupled: 2 disk-reserve `<4 GB` in `test_campaign.py`, 1 non-`.git` in `test_provenance_integrity.py`), **`4` skipped** (2 Windows Job Objects, 1 non-`.git` manifest check, 1 C99 native lib unbuilt) in `338.5s` |
| `scripts/run_integration_tests.py` | **15** of 22 integration tests | Omits 7 integration tests (`test_final_acceptance_closure.py`, `test_hard_deadline_integration.py`, persistent deadline case, etc.) |
| `cargo test --manifest-path rust/Cargo.toml -p amde_algir -p amde_egraph -p amde_acr` | **8** (`amde_algir: 5`, `amde_acr: 2`, `amde_egraph: 1`) | **8/8 PASSED** (`0` failed, `0` ignored) |
| `scripts/verify_manifest.py` (clean `1109cf8`) | **1,198** entries | **1,198/1,198 PASSED** (covers all 1,198 non-self tracked files in `1109cf8`) |

### Test-Quality Deficiencies Observed
1. **Unexercised native paths in CI:** `AMDE CI` runs all 538 tests with `_amde_v7_native` absent (so `test_v7_rust_parity.py` compares Python fallback vs Python fallback, and `test_v7_zero_copy_and_simd.py` skips aliasing tests); `v7-rust-acr.yml` installs `_amde_v7_native` but runs only 3 of 7 V7 test files.
2. **Weakened & non-discriminating assertions:** `test_v7_discovery_and_packaging.py:48` allows 4x time-budget overrun (`8.0s` for `2.0s`); `test_v7_concurrent_acr.py:24` passes on `executed or fallback_used` without ever exercising GPU concurrency on Linux CI.
3. **Missing negative & boundary tests:** Zero tests for `AMDEClassifier`/`AMDERegressor` `set_params()` alias sync, `n_features_in_` vs `feature_names_in_` consistency, continuous targets in `AMDEClassifier`, `TabularPreprocessor` mixed/categorical DataFrame -> float `ndarray`, C99 `Py_buffer` format/stride/overlap/register-bounds rejection, Rust `NativeTaskSpec` malformed dimensions, or `acr_gpu_benchmark_json(None, 0, ...)`.
4. **Test-hygiene bugs:** `tests/integration/test_amde2_runtime.py:371` mutates git-tracked `PERSISTENT_DEADLINE_TEST_RESULTS.json`; `test_v7_zero_copy_and_simd.py:110-124` leaks 6 thread-pool env vars.

---

## 5. Performance Methodology Audit

| Claim | Artifact / Source | Independent Verification & Methodology Critique | Audit Classification |
|---|---|---|---|
| **Rust Fused Discovery Suite `35.94x–37.84x` (single) & `131.34x–138.29x` (Rayon batch-8)** | `reports/v7/execution_benchmark.json`, `scripts/v7/run_v7_benchmarks.py:285-331` | Independently reproduced on `1109cf8`: `v6_pure_python=205.78 ms`, `v6_compiled_numpy=208.39 ms`, `rust_scalar=5.52 ms (37.3x–37.8x)`, `rust_simd=5.44 ms (37.9x–38.3x)`, `rust_rayon_batch8/8=1.52 ms (135.4x–137.1x)`. **Caveats:** (1) `138x` compares 4-thread parallel Rayon against 1-thread Python using 8 identical copies `[adam]*8` (hot L1/L2 cache); (2) SIMD contributes only `~1.5%` on small-dim discovery tasks (`5.52` vs `5.44 ms`); (3) only 5 reps, no IQR/bootstrap CI, no memory measurement. | **`PARTIALLY VERIFIED`** |
| **PyByteArray Zero-Copy FFI (`NativeAlgirProgram.step_bytearray_into`)** | `reports/v7/polyglot_and_scaling_benchmark.json`, `scripts/v7/benchmark_polyglot_and_scaling.py:291-308`, `rust/crates/amde_py/src/lib.rs:167-327` | Genuine in-place zero-copy on Rust side when all 10 `PyByteArray` buffers are 8-byte aligned. Independently reproduced: `dim=10`: `60.7 us` (NumPy) vs `1.3 us` (preloaded ZC, `46.7x`, drops to `3.0 us / 20.2x` if `np.copyto` included); `dim=2048`: `106.1 us` vs `72.2 us` (`1.47x`); `dim=65536`: `7800 us` vs `4546 us` (`1.72x`, `2854 us` / `2.73x` on warm pass). **Caveats:** Benchmark pre-populates reusable buffers outside timer while `step_compiled_numpy` allocates every iteration; GIL held continuously; silent copy fallback on unaligned `bytearray`; unused in production V7 engine; JSON falsely claims C++17 was `"Benchmarked cleanly"` despite `compiled_with_clang: false`. | **`PARTIALLY VERIFIED`** |
| **CUDA-Free Architecture (`cuda_used: false`)** | `rust/Cargo.toml`, `rust/Cargo.lock`, `src/amde/v7/*.py` | Confirmed zero CUDA crates in Cargo dependency tree and zero `torch`/`cupy`/`pycuda`/`cudarc` imports in `src/amde/v7/`. Host CUDA 12.6 NVRTC is restricted to standalone comparison script `scripts/v7/benchmark_gpu_cuda_vs_portable.py`. | **`REPRODUCED`** (architecture invariant only) |
| **Windows Quadro P2000 `135.01x` (DX12) / `104.78x` (Vulkan) & Intel UHD 630 `89.75x` GPU Speedups** | `reports/v7/windows_physical_gpu_acr_bench.json`, `rust/crates/amde_acr/src/lib.rs:416-457` | **CRITICAL FLAW:** Compares GPU against a **1-thread, un-SIMD, un-warmed scalar Rust loop** (`3,354.58 ms`, 1 trial, heap alloc inside timer). On the identical machine & workload (`2,097,152` elems × `60` steps, `f32` Adam), AMDE's own 6-thread AVX2+FMA CPU baseline (`windows_concurrent_cpu_gpu_bench.json`) runs in **`65.73–66.95 ms`** (50x faster!). True Quadro P2000 DX12 speedup is **`~5.4x`** (not `135.01x`); Intel UHD 630 DX12 is **`~2.6x–3.0x`** (not `89.75x`). `cpu_f64_simd_ms` runs a scalar loop; shader runs hardcoded toy Adam rather than AlgIR bytecode. | **`INVALID METHODOLOGY`** |
| **Concurrent CPU+GPU ACR (`windows_concurrent_cpu_gpu_bench.json`)** | `reports/v7/windows_concurrent_cpu_gpu_bench.json`, `rust/crates/amde_acr/src/lib.rs:569-850` | Single-trial sweep (1 warmup + 1 timed run per fraction, zero variance/CI). Quadro P2000 DX12 achieved `0.9985x` (parity, no speedup); Intel UHD 630 Vulkan swung from `0.423x` (`frac=0.5`) to `1.403x` (`frac=0.7`) on single trials. Not reproducible on WSL2 (no physical GPU). | **`NOT REPRODUCED`** (and single-trial methodology insufficient for speedup claims) |

---

## 6. Scientific Validity Audit

1. **Development-Exposed `OOD1..OOD8` vs Pristine `C1..C8` Overfitting:**
   - Rounds 1–5 (`reports/v7/discovery_benchmark_round{1..4,final}.json`) iteratively selected algorithmic components and budget-scaled MDL penalties (`0.002` / `0.025`) while observing `OOD1..OOD8`.
   - On exposed `OOD1..OOD8`, `AMDE_V7_Compute` beat `adam` by `+0.0319` (`0.8318` vs `0.7999`). On pristine unseen `C1..C8` (`reports/v7/omega_confirmatory_v1.json`), `V7_Omega_Compute` **lost** to `adam` by `-0.0308` (`0.6905` vs `0.7213`) and **lost** to `Optuna_TPE_Parametric` (`0.7133`) and even `V7_Baseline_Compute` (`0.6940`).
   - While `OMEGA_SKEPTICAL_AUDIT_AND_FINAL_REPORT.md` candidly acknowledges the `C1..C8` losses, PR #21 and `AMDE_V7_ARCHITECTURE_AND_RESULTS.md:35-42,116-137` still headline the development-exposed Round 5 `OOD1..OOD8` results as `"Final Confirmatory"`.
2. **Statistical Power & Sign-Flip Assumptions:**
   - Both studies run paired sign-flip tests over search seeds (`n=10` in Round 5, `n=5` in Omega) on a **fixed** 8-task suite. That tests seed-level stochasticity conditional on those 8 tasks, not generalization across independent task distributions.
   - At `n = 5` with $m = 5$ Holm-Bonferroni comparisons (`omega_confirmatory_v1.json`), $p_{\text{Holm}} \ge 5 \times (2/32) = 0.3125$, making statistical significance mathematically unreachable regardless of effect size.
3. **Baseline Fairness & Confounding Asymmetries:**
   - **Validation selection bias:** `scripts/v7/run_v7_omega_confirmatory.py:215-285` enables `use_stability=True` + MDL penalty exclusively for `V7_Omega`/`V7_Baseline`, while disabling it (`use_stability=False`) for `AMDE_V6_Full`, `Random`, `RegEvo_LionStyle`, and `Optuna_TPE_Parametric`.
   - **Evaluator-speed confounding in Protocol B:** Comparing Rust-evaluated V7 (`495` evals in `2.0s`) against pure-Python `AMDE_V6_Full` (`10.6` evals) and `Random` (`9.6` evals) measures Rust VM throughput, not AutoML/discovery algorithmic superiority.
   - **Track 7.2 & 7.5 status:** Track 7.2 (LSH) degraded validation (`0.5828` vs `0.5898`) and is disabled in `omega_default()`; Track 7.5 (meta-policy ledger) was unexercised in `omega_confirmatory_v1.json`.
4. **No Predictive AutoML Superiority Claimed/Proven for `AMDERegressor`:** No `official_automl_qual_v3` Arena benchmark has been executed for `AMDERegressor` against AutoGluon/FLAML.

---

## 7. Packaging and Checksum Audit

| Check | Result on Clean `1109cf8` | Details |
|---|---|---|
| **`SHA256SUMS.txt` Integrity** | **PASS (on clean `1109cf8`)** | `1198/1198` entries verified; matches all `1198` non-self git-tracked files in `1109cf8`. Local working tree had staged revert to `627ecbd` plus mutated `PERSISTENT_DEADLINE_TEST_RESULTS.json`. |
| **Wheel Build (`amde_automl-6.0.0-py3-none-any.whl`)** | **DEFECTIVE FOR ALPHA** | 204 entries; includes `amde/v7/*.py` (`7.0.0.dev0`) inside version `6.0.0` (`Production/Stable`); omits `config/default.json`; omits `amde-v7` console script. |
| **Sdist Build (`amde_automl-6.0.0.tar.gz`)** | **DEFECTIVE FOR ALPHA** | 253 entries; omits `rust/` entirely (cannot build native Rust core from sdist) and omits `config/default.json`. |
| **Clean Wheel Install & CLI Smoke** | **PARTIAL FAIL** | `import amde, amde.v7` and `python -m amde.v7 --version` succeed; `amde --root /tmp/... doctor` **fails with exit 2** (`config/default.json` missing); `amde-v7` script does not exist; `python -m amde.runtime.amde2 --help` prints empty output; `amde doctor` prints stale `AMDE 1.3.0`. |
| **Version Consistency** | **FAIL** | 5 conflicting versions (`1.3.0`, `6.0.0b1`, `6.0.0`, `0.7.0.dev0`, `7.0.0.dev0`) + premature local tag `v7.0.0-alpha.1`. |
| **Optional Dependencies** | **PARTIAL** | Heavy tabular stack (`lightgbm`, `xgboost`, `catboost`, `pandas`, `matplotlib`) is unconditional in `[project.dependencies]`; `amde-v7-native` is not declared in optional dependencies; `v7-rust-acr.yml` works around this via `--no-deps`. |

---

## 8. V6 Compatibility Audit

- **Immutable V6 Artifacts (`v6.0.0` tag, `results/arena/official/*`, `research/v6/artifacts/*`):** **VERIFIED UNTOUCHED** (`git diff 7a56eec..1109cf8 -- results/arena/official research/v6/artifacts` is empty; `v6.0.0^{}` remains `1d983e171d9c0ae370c55b45e099750871221e23`).
- **Core V6 Runtime Source Files:** **MODIFIED BY PR #21** — despite PR #21 targeting `release-amde-automl`, commits `0573d01` and `627ecbd` modified 8 core V6 files (`src/amde/__init__.py`, `engine.py`, `wrapper.py`, `evaluation/pipeline.py`, `evaluation/sealed.py`, `ledger/__init__.py`, `ledger/event_ledger.py`, `validation/split.py`) plus `pyproject.toml`, `README.md`, and `docs/GETTING_STARTED*.md`.
- **Backward-Compatibility Risks Introduced:**
  - `AMDEClassifier` regression tests (`test_automl_regressor.py`, V6 unit tests) pass, **but** existing `AMDEClassifier` / `TabularPreprocessor` / C99 `algir_kernel.c` defects remain unfixed (CRIT-02, HIGH-02, HIGH-03).
  - Merging PR #21 into `release-amde-automl` without bumping `pyproject.toml` off `6.0.0` breaks V6.0.0 release immutability.

---

## 9. Remaining Limitations

1. **Unverified Hardware Targets:** `AVX-512F`, `AArch64 NEON` (untested in CI because `test_v7_zero_copy_and_simd.py` is omitted), and `macOS Metal` GPU execution remain unverified on target silicon.
2. **GPU Scope Limitation:** `amde_acr` `wgpu` compute executes only a hardcoded `f32` toy Adam WGSL shader (`grad = g + 0.01*x`), not arbitrary compiled `AlgIR` programs.
3. **Hosted Cloud Notebooks & Arena:** Google Colab / Kaggle cloud executions and `official_automl_qual_v3` Docker Arena runs for `AMDERegressor` remain unexecuted.
4. **No Confirmed OOD Discovery Superiority:** Zero-prior `V7_Omega` has not demonstrated statistically significant OOD superiority over `Random`, `AMDE_V6_Full`, `RegEvo`, `Optuna_TPE_Parametric`, or `adam` on an unseen confirmatory suite.

---

## 10. Exact Remediation Checklist (Required Before Re-Review for Alpha)

1. **Release Branch & Versioning (CRIT-01, HIGH-05, HIGH-07):**
   - [ ] Retarget PR #21 away from `release-amde-automl` to a dedicated V7 branch (`release/amde-v7-alpha`), keeping V6 stable `release-amde-automl` strictly untouched.
   - [ ] Delete premature local tag `v7.0.0-alpha.1`; align PEP 440 pre-release version (`7.0.0a1`) across `pyproject.toml`, `amde.__version__`, `amde.v7.__version__`, `rust/crates/amde_py/pyproject.toml`, and `src/amde/cli.py`; update classifier to `Development Status :: 3 - Alpha`.
   - [ ] Add `amde-v7 = "amde.v7.cli:main"` to `[project.scripts]`, package default config inside `src/amde/`, add `__main__` guard to `src/amde/runtime/amde2.py`, and include `rust/` in sdist (or document wheel-only native distribution explicitly).
   - [ ] Clean local git index/working-tree drift and reconcile PR #21 body and `docs/v7/*.md` to the exact final commit SHA.
2. **C99 & Rust Memory / Input Safety (CRIT-02, HIGH-01):**
   - [ ] Rewrite `src/amde/v6/_native/algir_kernel.c` to enforce `PyBUF_STRIDES | PyBUF_FORMAT` (+ `PyBUF_WRITABLE`), strict host-endian `double` format, `ndim == 1`, unit strides, overflow-checked sizes, non-overlapping output spans, and exact-once reverse `PyBuffer_Release`.
   - [ ] Harden `src/amde/v6/_native/algir_core.c`: zero-init `vec_regs`, validate `< n_regs` and non-NULL pointers, validate `m_reg`/`v_reg`/`d_reg`, reject negative instruction counts / `NULL` buffers / scratch-size overflow, and add `test_v7_c99_buffer_safety.py`.
   - [ ] Implement upfront `NativeTaskSpec::validate()` with checked arithmetic and slice/index bounds checks in `rust/crates/amde_algir/src/lib.rs`, mapping validation errors to `PyValueError`/`PyOverflowError` instead of relying on `catch_unwind` panics; fix unchecked `n_m + n_v + n_d` and negative register clamping in `CompiledProgram::from_code_bytes`.
   - [ ] Validate `elements > 0`, workgroup bounds, and software-adapter filtering in `amde_acr::run_gpu_benchmark` / `run_concurrent_cpu_gpu`; wrap `NativeAlgirProgram` methods in `guard_panic` and correct GIL docstring.
3. **Python Scikit-Learn & Preprocessor Contracts (HIGH-02, HIGH-03, MED-05):**
   - [ ] Remove `__init__` parameter mutation in `AMDEClassifier`; synchronize `time_budget`/`time_budget_s` and `seed`/`random_state` inside `set_params()` on both `AMDEClassifier` and `AMDERegressor`.
   - [ ] Fix `n_features_in_` to reflect raw input feature count (matching `len(feature_names_in_)`); enforce discrete `type_of_target` check in `AMDEClassifier.fit()`; use duplicate-aware splitting for `AMDERegressor` holdout; populate `budget_ledger_` on expired deadline in `AMDERegressor.fit()`.
   - [ ] Guard `TabularPreprocessor.transform()` against raw numeric `ndarray` inputs when fitted on mixed/categorical DataFrames and validate `arr.shape[1] == self.n_features_in_`.
   - [ ] Forward `task_type` and `metric` in `create_sealed_holdout()`.
4. **Performance & Scientific Integrity (CRIT-03, HIGH-06, HIGH-07):**
   - [ ] Fix `amde_acr::run_gpu_benchmark` to compare GPU against warmed multi-trial (`n >= 10`) `run_adam_partition_f32` (Rayon + AVX2/FMA) with median + IQR + 95% CI, retract the invalid `135.01x`/`89.75x` claims, and fix `cpu_f64_simd_ms`.
   - [ ] Fix `scripts/v7/benchmark_polyglot_and_scaling.py` so uncompiled C++17 is marked `NOT_BENCHMARKED` rather than `"Benchmarked cleanly"`.
   - [ ] Relabel Round 5 `OOD1..OOD8` tables strictly as development-exposed non-confirmatory ablations; equalize validation selection (`use_stability`) across all baselines; qualify `C1..C8` (`n=5`) as inconclusive exploratory evidence until a powered (`n >= 12`) confirmatory run is completed.
5. **CI & Test Hygiene (HIGH-04, MED-01, MED-02, MED-03):**
   - [ ] Run all 7 `tests.unit.test_v7_*` modules (plus new C99/Rust/sklearn regression tests) inside `.github/workflows/v7-rust-acr.yml` with `assert NATIVE_AVAILABLE is True`.
   - [ ] Stop `tests/integration/test_amde2_runtime.py` from mutating root `PERSISTENT_DEADLINE_TEST_RESULTS.json`; restore all 7 env vars in `test_v7_zero_copy_and_simd.py`; regenerate `SHA256SUMS.txt` on the final clean commit.
