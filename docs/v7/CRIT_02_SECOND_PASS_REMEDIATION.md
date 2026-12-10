# AMDE V7.0 — CRIT-02 Second-Pass C99 Remediation Report

**Target Branch:** `fix/amde-v7-alpha-redteam`
**Base Commit (First-Pass Audit Tip):** `597155a39a84463e1ff517080c470cb62889a27c`
**First-Pass C99 Commit:** `060924a287abafb1238f1c1afda566a2704bc042`
**Date:** 2026-12-10

---

## 1. Original Findings & Reproductions

Independent red-team verification against `060924a` / `597155a` confirmed that while original `vec_regs` uninitialized pointer-array dereferences, output-register index bounds, PEP 3118 format/stride/ndim/overlap checks, and exact-once `PyBuffer_Release` cleanup were fixed, five defects (`NEW-01` through `NEW-05`) remained open:

1. **`NEW-01` (HIGH — Memory Disclosure / C99 UB):** `amde_algir_step` allocated `double stack_scratch[4096]` and `malloc()` heap scratch without initialization or per-register defined-state tracking, allowing `m_reg=10, m_is_vec=1` or `OP_CONST(out_is_vec=1, out_reg=10)` to return `rc = 0` and copy uninitialized stack garbage or freed glibc heap contents (`4,088 / 4,104` `0x41`-sprayed bytes) into `out_m`.
2. **`NEW-02` (HIGH — Alignment UB / UBSan Abort):** `amde_validate_linear_f64_buffer` omitted `double` alignment validation, accepting `addr % 8 == 1` PEP 3118 `float64` views and triggering a live `SIGABRT` (`exit 134`) under UBSan at `algir_core.c:544:21`.
3. **`NEW-03` (HIGH — V6 2D Regression):** `step_native_c` passed 2D C-contiguous arrays straight to `step_compiled`, causing `cpython_ext` to reject valid 2D V6 tensors while `ctypes_cdll` and `step_compiled_numpy` accepted them.
4. **`NEW-04` (MEDIUM — C99 Correctness):** Missing finiteness checks on `m`/`v`/`om`/`ov`/`t_val`/`lr_val`, scalar `OP_CONST` able to overwrite fixed input registers (`REG_T..REG_XN`), missing unconditional `(uint64_t)dim <= SIZE_MAX / sizeof(double)` guard when `n_scratch == 0`, and `int32_t *` passed to `PyArg_ParseTuple` `"i"`.
5. **`NEW-05` (MEDIUM — Test Quality & CI):** `test_v7_c99_buffer_safety.py` lacked `algir_core.c` register/bytecode safety tests, relied exclusively on Python 3.12+ PEP 688 `TrackedBuffer` (broken on Python 3.10/3.11), and caught broad `Exception` on `_algir_native` import (masking missing transitive dependencies like `sklearn`).

---

## 2. `NEW-01` through `NEW-05` Remediation Status

| ID | Status | Summary of Verification |
|---|---|---|
| **`NEW-01`** | **RESOLVED** | `stack_scratch` zero-initialized via `memset`, heap scratch allocated via `calloc`, per-register `uint8_t reg_state[MAX_TOTAL_REGS]` (`REG_UNDEF` / `REG_SCALAR` / `REG_VEC`) enforced on every read/write/output assignment, and `OP_CONST` with `out_is_vec != 0` rejected (`rc = -1` / `ValueError`). Stack & `0x41` heap disclosure reproducers verified rejected with `ValueError` and `0` leaked bytes. |
| **`NEW-02`** | **RESOLVED** | Portable ISO C99 `AMDE_DOUBLE_ALIGN` (`offsetof` probe, no C11 `_Alignof`) enforced on all 10 math buffers (`g..px`, `out_x..out_d`) before any `(double *)` cast. Misaligned `addr % 8 == 1` input/output reproducers verified rejected with `ValueError`; zero UBSan aborts. |
| **`NEW-03`** | **RESOLVED** | `_validate_and_linearize_native_c_array` in `src/amde/v6/backends.py` validates native `float64`, `ndim in (1, 2)`, C-contiguity, 8-byte alignment, and consistent shapes, taking an explicit zero-copy `.reshape(-1)` view and reshaping outputs back identically across `cpython_ext` and `ctypes_cdll`. Fortran/3D/`float32`/`>f8` remain rejected cleanly (`ValueError`). |
| **`NEW-04`** | **RESOLVED** | Added `m`/`v`/`t_val`/`lr_val`/`om`/`ov`/`od` finiteness checks (`-2`), blocked writes to fixed registers `0..9` for all ops, enforced unconditional `dim` byte-size overflow guard and internal `amde_ptrs_overlap` checks in `algir_core.c`, and parsed `PyArg_ParseTuple` `"i"` into `int` temporaries with `INT32` range checks. |
| **`NEW-05`** | **RESOLVED** | Expanded `tests/unit/test_v7_c99_buffer_safety.py` to 13 test methods covering `algir_core.c` register safety, alignment, partial overlaps, subprocess crash containment, cross-version C `PyBufferProcs` acquisition/release symmetry (`_amde_test_buf_tracker`), explicit `sys.version_info >= (3, 12)` PEP 688 gating, and strict `_load_algir_native()` without silent transitive skips (`AMDE_REQUIRE_C99_NATIVE=1` in CI). |

---

## 3. Source Changes (Isolated C99 Second-Pass Scope)

Only the following files were modified or added in this commit (zero unrelated Rust/ACR or packaging edits):
- `src/amde/v6/_native/algir_core.c`
- `src/amde/v6/_native/algir_kernel.c`
- `src/amde/v6/backends.py`
- `tests/unit/test_v7_c99_buffer_safety.py`
- `.github/workflows/v7-rust-acr.yml` (`AMDE_REQUIRE_C99_NATIVE: "1"` env var on native test step)
- `docs/v7/CRIT_02_SECOND_PASS_REMEDIATION.md`

---

## 4. Register Initialization & Defined-State Rules (`algir_core.c`)

1. **Storage Initialization (Defense-in-Depth):**
   - Stack scratch (`scratch_elems <= 4096`): `memset(stack_scratch, 0, (size_t)scratch_elems * sizeof(double))`.
   - Heap scratch (`scratch_elems > 4096`): `calloc((size_t)scratch_elems, sizeof(double))`.
   - Register arrays `vec_regs`, `scalar_regs`, and `reg_state` are zero-initialized (`REG_UNDEF = 0`).
2. **Initial Register States:**
   - `0..5` (`REG_G`, `REG_X`, `REG_M`, `REG_V`, `REG_PREV_G`, `REG_PREV_X`): `REG_VEC` (and valid `double *` pointers).
   - `6..9` (`REG_T`, `REG_LR`, `REG_GN`, `REG_XN`): `REG_SCALAR` (`vec_regs[6..9] == NULL`).
   - `10..n_regs-1`: `REG_UNDEF` until written by an instruction in `amde_exec_slice`.
3. **Instruction & Output Contracts:**
   - **Immutable Fixed Registers:** Every instruction MUST satisfy `NUM_FIXED_REGS <= out_reg < n_regs` (both scalar and vector writes to `0..9` return `-1`).
   - **Boolean Flag Strictness:** `out_is_vec`, `a_is_vec`, `b_is_vec`, `m_is_vec`, `v_is_vec`, `d_is_vec` must be `0` or `1`.
   - **`OP_CONST`:** Strictly scalar-only (`out_is_vec == 0` required; sets `REG_SCALAR`). Any `OP_CONST` with `out_is_vec != 0` returns `-1`.
   - **Type-Matched Operands:** Every opcode validates `reg_state[arg] == REG_VEC` (when `*_is_vec == 1`) or `reg_state[arg] == REG_SCALAR` (when `*_is_vec == 0`) before reading, and sets `reg_state[out_reg]` only after successful execution.
   - **Output Assignment (`amde_assign_output_reg`):** Verifies `reg_state[reg_idx]` matches `is_vec` (`REG_VEC` vs `REG_SCALAR`) and checks `amde_check_finite_bounded` across every element written to `om`, `ov`, and `od` (`-2` on non-finite/overflow).

---

## 5. Alignment Contract (`algir_kernel.c`)

- Portable ISO C99 probe (no C11 `_Alignof`):
  ```c
  struct amde_double_align_probe { char pad; double val; };
  #define AMDE_DOUBLE_ALIGN (offsetof(struct amde_double_align_probe, val))
  ```
- Every math buffer (`g`, `x`, `m`, `v`, `pg`, `px`, `out_x`, `out_m`, `out_v`, `out_d`) must satisfy `((uintptr_t)buf->buf % (uintptr_t)AMDE_DOUBLE_ALIGN) == 0` in `amde_validate_linear_f64_buffer` before any `(double *)` cast.
- Misaligned buffers fail cleanly with `ValueError` and release all 11 acquired `Py_buffer` handles exact-once via `cleanup:`.
- `amde_buffers_overlap` and `algir_core.c`'s `amde_ptrs_overlap` both use overflow-free address-subtraction comparisons (`a_start <= b_start ? (b_start - a_start) < a_len : (a_start - b_start) < b_len`).

---

## 6. V6 2D Provider Compatibility (`src/amde/v6/backends.py`)

`_validate_and_linearize_native_c_array` enforces uniform preconditions for both `cpython_ext` (`_algir_native`) and `ctypes_cdll` (`_algir_core`):
- Accepts `1D` and `2D` C-contiguous native-endian `float64` arrays with positive non-empty shape and 8-byte alignment, matching `g.shape` across all 6 inputs.
- Uses zero-copy `arr.reshape(-1)` (verified same base address and `C_CONTIGUOUS`) for dispatch, then reshapes `(out_x, out_m, out_v, out_delta)` back to `g.shape`.
- Explicitly rejects Fortran-order (`F_CONTIGUOUS` non-C-contiguous), strided, 0D, 3D+, `float32`, `>f8`, and misaligned inputs with `ValueError` on **both** `cpython_ext` and `ctypes_cdll` (zero silent Fortran flattening).

---

## 7. Cross-Version Buffer-Release Strategy

1. **`test_cross_version_c_buffer_release_symmetry`:** Dynamically compiles a minimal CPython 3.10+ `PyBufferProcs` (`bf_getbuffer`/`bf_releasebuffer`) extension (`_amde_test_buf_tracker`) in `tempfile.TemporaryDirectory()` and verifies `(acquire_count, release_count, active_exports) == (1, 1, 0)` on partial acquisition failure (`BUF_OD`), post-acquisition validation failure (`float32`), and successful `status == 0`.
2. **`test_array_export_lock_released_on_all_python_versions`:** Verifies `array.array.append()` succeeds after validation failure across Python 3.10–3.14 without requiring a C compiler.
3. **`test_pep688_tracked_buffer_release_symmetry`:** Explicitly gated with `@unittest.skipUnless(sys.version_info >= (3, 12), ...)` (removing the ineffective `hasattr(memoryview, "__class__")` check).

---

## 8. Exact Native Test Counts (Isolated `/tmp` Build, Python 3.12.15, Real `_algir_native`)

- **Compiler Checks (`cc` -> `python-zig cc`, Clang 22.1.8):**
  - `algir_core.c` with `-O2 -std=c99 -Wall -Wextra -Werror -pedantic`: **PASS (`0` warnings)**.
  - `algir_kernel.c` with `-O2 -std=c99 -Wall -Wextra -Werror`: **PASS (`0` warnings)**.
- **`AMDE_REQUIRE_C99_NATIVE=1 python -m unittest tests.unit.test_v7_c99_buffer_safety -v`:** **`13/13 PASSED` (`0` failed, `0` skipped)**.
- **`AMDE_REQUIRE_C99_NATIVE=1` missing-extension negative test:** Raised `ImportError` immediately (no silent skip).
- **`tests.unit.test_v6_adaptive_dispatch` (with real `_algir_native` loaded):** **`10/10 PASSED` (`0` failed, `0` skipped)**.
- **`tests.unit.test_v6_foundation` (separate run):** `22 passed, 1 skipped ('PyTorch is optional'), 1 failed` — unrelated pre-existing version assertion failure at `tests/unit/test_v6_foundation.py:432` (`AssertionError: '7.0.0a1' != '6.0.0'`) left visible and untouched per Phase 6.

---

## 9. Sanitizer Results

- **ASan + UBSan Standalone C Harness (`-O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer`):**
  - Valid stack (`dim=16`) + valid `calloc` heap (`dim=1500, n_regs=14` -> `6000` doubles), unwritten stack/heap scratch outputs (`-1`), unwritten scratch reads (`-1`), `OP_CONST(out_is_vec=1)` (`-1`), fixed scalar reg overwrite (`-1`), pointer overlap (`-1`), `INT64_MAX` overflow (`-1`), `NULL` ptr (`-1`), and `NaN` in `m` (`-2`) -> **`ASAN_UBSAN_CORE_PASS2_ALL_OK` (exit `0`, `0` sanitizer errors)**.
- **UBSan-Instrumented CPython Extension (`_algir_native_ubsan.so`, `-O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all`):**
  - Executed all `13/13` tests in `tests.unit.test_v7_c99_buffer_safety` -> **`13/13 OK` (`0` skipped)**.
  - Re-ran OpenCode's exact stack disclosure, `0x41`-sprayed glibc heap disclosure (`dim=513, n_regs=18`), and misaligned `double *` (`addr % 8 == 1`) reproducers -> **`UBSAN_PASS2_ALL_13_TESTS_AND_ALL_3_OPENCODE_REPRODUCERS_CLEAN` (exit `0`, `0` UBSan aborts, `0` leaked bytes)**.

---

## 10. V6 Numerical Parity Results

Verified across all 9 existing V6 optimizer baselines (`sgd`, `momentum`, `nesterov`, `sign_sgd`, `adagrad`, `rmsprop`, `adam`, `adamw`, `lion`) on dims `1`, `7`, `64`, `513`, and 2D `(4, 4)` against `step_reference_ast` and `step_compiled_numpy`:
- **`cpython_ext` (`_algir_native`):** `45/45` cases (`9` baselines × `5` shapes) **PASS (`max_abs_diff < 1e-12`)**; identical `ValueError` rejections on Fortran-order, `float32`, `>f8`, and 3D arrays.
- **`ctypes_cdll` (`_algir_core.so`):** `45/45` cases (`9` baselines × `5` shapes) **PASS (`max_abs_diff < 1e-12`)**; identical `ValueError` rejections on Fortran-order, `float32`, `>f8`, and 3D arrays.

---

## 11. Remaining Limitations

1. **Unrelated Version-Governance Failure (`test_v6_foundation.py:432`):** Fails because `amde.__version__` is `"7.0.0a1"` while the V6 test still asserts `"6.0.0"`. Intentionally left untouched in this C99 remediation commit.
2. **Host Tooling Boundaries:** Host lacks MemorySanitizer (`MSan`), Valgrind, and a local Python 3.10/3.11 interpreter; uninitialized-memory guarantees were verified via `memset`/`calloc` + explicit `reg_state` validation + live heap-spray testing, and Python 3.10/3.12 cross-version CI coverage is configured in `.github/workflows/v7-rust-acr.yml`.
3. **Direct `_algir_core.so` (`ctypes`) Callers:** Callers invoking `amde_algir_step` directly via `ctypes` bypass `algir_kernel.c` PEP 3118 alignment validation; alignment remains the caller's responsibility on the raw C ABI (`step_native_c` enforces 8-byte alignment for both providers).

---

## 12. Commit & Verdict

- **Parent Commit:** `597155a39a84463e1ff517080c470cb62889a27c` (`fix/amde-v7-alpha-redteam`)
- **Second-Pass C99 Remediation Commit:** Committed as the immediate child of `597155a39a84463e1ff517080c470cb62889a27c` on `fix/amde-v7-alpha-redteam` (exact SHA recorded in commit output).

> **Verdict:** **`CRIT_02_READY_FOR_SECOND_INDEPENDENT_AUDIT`**
