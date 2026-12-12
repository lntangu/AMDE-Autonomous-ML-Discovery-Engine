# AMDE V7.0 — CRIT-02 Cross-Platform Closure Remediation Report

**Repository:** `lntangu/AMDE-Autonomous-ML-Discovery-Engine`
**Remediation Branch:** `fix/amde-v7-alpha-redteam`
**Baseline Commit:** `eb695d74f4b856998cfe1ab75303104c5cd65b16` (Parent: `597155a39a84463e1ff517080c470cb62889a27c`)
**Previous Verdict Addressed:** `CONDITIONAL — SPECIFIC ISSUES REMAIN` (`CRIT_02_SECOND_PASS_INDEPENDENT_VERIFICATION.md`)
**Date:** 2026-12-10

---

## 1. Exact Baseline & Closure Commit Scope

- **Baseline Commit:** `eb695d74f4b856998cfe1ab75303104c5cd65b16` (`fix(v7-c99): resolve CRIT-02 second-pass memory safety, alignment, 2D parity, and test defects`).
- **Pre-existing Main Workspace:** Unchanged at `research/amde-v7-rust-native-acr` (`1109cf81184489835daaae2819a337579a4b3b6c`); PR #21 metadata and `release-amde-automl` remain untouched.
- **C99 Cross-Platform Closure Commit (this change set, committed locally on `fix/amde-v7-alpha-redteam` — exact SHA recorded in commit output):**
  - `src/amde/v6/_native/algir_core.c`
  - `src/amde/v6/_native/algir_kernel.c`
  - `src/amde/v6/backends.py`
  - `tests/unit/test_v7_c99_buffer_safety.py`
  - `.github/workflows/v7-rust-acr.yml`
  - `docs/v7/CRIT_02_CROSS_PLATFORM_CLOSURE.md`
- **Separate Version-Governance Follow-Up Commit:** Tracked in its own dedicated follow-up commit after this C99 commit (see Section 12).

---

## 2. `NEW-2ND-01` — Cross-Platform C Buffer Tracker Remediation

Fixed in `tests/unit/test_v7_c99_buffer_safety.py` (`_compile_temp_c_tracker`, `_require_c99_native`, `test_cross_version_c_buffer_release_symmetry`) and `.github/workflows/v7-rust-acr.yml`:

1. **`setuptools`-Based Temporary `Extension` Build:** `_compile_temp_c_tracker(tmpdir, required=...)` writes `_amde_test_buf_tracker.c` and a temporary `setup_tracker.py` inside an isolated `tempfile.TemporaryDirectory()`, invoking `sys.executable setup_tracker.py build_ext --build-lib ... --build-temp ...` using the active interpreter's `Python.h` include path and `EXT_SUFFIX`.
2. **Platform-Aware Compiler & Linker Support:**
   - **Linux / POSIX:** Uses `setuptools` (`-O2 -std=c99 -Wall -Wextra -Werror`) with an explicit POSIX retry passing `LDSHARED="$CC -shared"` when toolchain wrappers (e.g. `python-zig cc`) reject GNU-ld-specific `sysconfig` flags (`--exclude-libs`).
   - **macOS (`darwin`):** Sets `-bundle -undefined dynamic_lookup` on both `setuptools` `LDSHARED` retry and fallback manual linking, resolving the `ld64` missing Python symbol failure.
   - **Windows (`win32`):** Uses `setuptools` MSVC discovery first (`extra_compile_args=['/O2', '/W3']`), and `.github/workflows/v7-rust-acr.yml` adds `ilammy/msvc-dev-cmd@v1` on Windows runners plus installs `setuptools` and `wheel` explicitly.
3. **Provenance & Fail-Closed Enforcement:**
   - Imports strictly from `tmpdir / build_lib / f"_amde_test_buf_tracker{ext_suffix}"`, asserting `Path(mod.__file__).resolve() == expected_path.resolve()` and verifying `CTrackedDoubleBuffer`, `CTrackedDoubleBuffer.stats`, and `CNullEmptyByteBuffer`.
   - When `AMDE_REQUIRE_C99_NATIVE=1`, missing `Python.h`, missing compiler, build failure, suffix mismatch, or import/symbol failure raises `RuntimeError` immediately — **never `skipTest`**.
   - Independently verified locally: monkeypatching `sysconfig.get_path('include')` to `/nonexistent_include` with `AMDE_REQUIRE_C99_NATIVE=1` raised fatal `RuntimeError` (`0` skips).

---

## 3. Python Version Matrix

`pyproject.toml` declares Python `>=3.10` (`3.10`, `3.11`, `3.12`, `3.13`, `3.14`).

| Python Version | Local Audit Host Status | Native `test_v7_c99_buffer_safety.py` | Remote GitHub CI Status (`.github/workflows/v7-rust-acr.yml`) |
|---|---|---|---|
| **Python 3.10** | **UNAVAILABLE** locally (no interpreter installed) | Not executed locally | Configured in matrix (`"3.10"`); **PENDING** remote execution (branch unpushed) |
| **Python 3.11** | **UNAVAILABLE** locally (no interpreter installed) | Not executed locally | Added to matrix (`"3.11"`); **PENDING** remote execution (branch unpushed) |
| **Python 3.12 (3.12.15)** | **AVAILABLE** (with `Python.h` + build tools) | **14/14 PASS** (`0` skipped) in both editable and non-editable wheel layouts + UBSan | Configured in matrix (`"3.12"`); **PENDING** remote execution (branch unpushed) |
| **Python 3.14 (3.14.4)** | System interpreter lacks `Python.h` (`python3-dev` absent) | Not executed for C-API build | Outside CI workflow matrix (`3.10`, `3.11`, `3.12`) |

No Python 3.10 or 3.11 execution results are claimed without running them; Python 3.10/3.11 static AST compatibility (`ast.parse(..., feature_version=(3, 10))`) passed cleanly, and cross-version CI verification remains **PENDING** remote execution after branch push.

---

## 4. OS / Compiler Build Matrix & CI Configuration

`.github/workflows/v7-rust-acr.yml` configuration verified:

- **Triggers:** `on.push.branches` includes `"fix/amde-v7-*"` (covering `fix/amde-v7-alpha-redteam`), `"research/amde-v7-*"`, and `"release/amde-v7-*"`; existing PR triggers (`release-amde-automl`, `release/amde-v7-alpha`) preserved unchanged.
- **Matrix:** `os: [ubuntu-latest, windows-latest, macos-latest]` × `python-version: ["3.10", "3.11", "3.12"]` (`9` matrix cells).
- **CI Steps Added / Hardened:**
  - `ilammy/msvc-dev-cmd@v1` for `runner.os == 'Windows'`.
  - Installs `setuptools wheel maturin numpy scipy scikit-learn pyyaml psutil pytest tomli` and builds C99 inplace (`pip install --no-deps -e .`).
  - Asserts both `amde.v6._algir_native` AND portable `_algir_core.{so,dll,dylib}` load and report matching `amde_algir_instr_bytes() == 32` and `amde_algir_double_align() == ctypes.alignment(ctypes.c_double)`.
  - Runs `AMDE_REQUIRE_C99_NATIVE=1 python -m pytest tests/unit/test_v7_*.py -ra` and `AMDE_REQUIRE_C99_NATIVE=1 python -m pytest tests/unit/test_v6_adaptive_dispatch.py tests/unit/test_v6_hardware_detection.py -ra`.
- **Execution State:** **Local Linux x86_64 (`clang 22.1.8` / `python-zig cc`, Python 3.12.15) VERIFIED; Windows & macOS CI runners PENDING remote execution (local branch intentionally unpushed).**

---

## 5. `NEW-2ND-02` — Subprocess Provenance (`test_subprocess_crash_containment_for_c99_reproducers`)

- `_build_provenance_subprocess_env()` derives `native_path = Path(self.mod.__file__).resolve()`, sets `AMDE_EXPECTED_NATIVE_FILE`, strips repository `ROOT` and `ROOT / "src"` from `PYTHONPATH` whenever the active package root differs (preventing source-tree shadowing of non-editable wheels), prepends `pkg_root` only when it is outside stdlib `purelib`/`platlib`, and executes the child with `cwd=tempfile.gettempdir()`.
- The child script imports `amde.v6._algir_native`, asserts `Path(nat.__file__).resolve() == Path(os.environ["AMDE_EXPECTED_NATIVE_FILE"]).resolve()` (`PROVENANCE_OK:...`), and replays all 9 crash/disclosure/misalignment cases.
- **Independently Tested on Both Layouts:**
  1. **Editable / Source Build (`/tmp/closure_src_*`):** **14/14 PASS** (`_algir_native` loaded from `/tmp/closure_src_*/src/amde/v6/`).
  2. **Non-Editable Installed Wheel (`/tmp/closure_whl_*`):** Built `amde_automl-7.0.0a1-cp312-cp312-linux_x86_64.whl` (verified containing both `_algir_native.cpython-312-x86_64-linux-gnu.so` and `_native/_algir_core.so`), extracted to `site-packages/`, planted a corrupted `STALE_SHADOW_SENTINEL` binary in `repo/src/amde/v6/`, and ran `PYTHONPATH=.../site-packages AMDE_REQUIRE_C99_NATIVE=1 python .../test_v7_c99_buffer_safety.py -v` -> **14/14 PASS** (`0` skipped; child confirmed importing strictly from `site-packages/amde/v6/`). *(Note: running `python -m unittest tests.unit...` from a checkout with `src/` triggers repo `tests/__init__.py` source-path injection; wheel runs invoke the test file directly without `tests/__init__.py` shadowing.)*

---

## 6. `NEW-2ND-03` — Provider Identity & Parity Tests

`test_v6_1d_and_2d_c_contiguous_provider_parity_and_rejections` now explicitly tests all three paths independently:

1. **`cpython_ext`:** Asserts `backends.native_backend_info()["provider"] == "cpython_ext"`, verifies **all 9 optimizer baselines** across `(1,), (7,), (64,), (513,), (4, 4), (1, 4)` (54 baseline-shape cases) against both `step_compiled_numpy` and `step_reference_ast` (`atol=1e-12`, exact output shapes), and verifies `ValueError` rejections on Fortran 2D, 3D, 0D, `float32`, `>f8`, misaligned `float64`, incompatible shape `(3,)` vs `(4,)`, and empty `(0,)`.
2. **`ctypes_cdll` (Isolated Subprocess):** Blocks `amde.v6._algir_native` and `_algir_native` via `sys.meta_path`, asserts `backends.native_backend_info()["provider"] == "ctypes_cdll"` and `Path(_CTYPES_CORE_LIB._name).parent == EXPECTED_CORE_DIR`, and executes the exact same 9 baselines × 6 shapes (54 cases) + 8 invalid-input rejections.

---

## 7. `NEW-2ND-04` — Strict ISO C99 NULL Pointer Arithmetic Correction

- **Fix in `src/amde/v6/_native/algir_core.c`:**
  - `amde_exec_slice` checks `if (count <= 0) return 0; if (!instrs) return -1;` before indexing `instrs`.
  - `amde_algir_step` guards every slice pointer before calling `amde_exec_slice`:
    ```c
    const AlgInstr *m_instrs = (n_m > 0) ? instrs : NULL;
    const AlgInstr *v_instrs = (n_v > 0) ? (instrs + n_m) : NULL;
    const AlgInstr *d_instrs = (n_d > 0) ? (instrs + n_m + n_v) : NULL;
    ```
  - Zero pointer arithmetic (`NULL + 0`) occurs when `code_ptr == NULL` and `total_instrs == 0`.
- **Regression Coverage:**
  - `CNullEmptyByteBuffer` in `CTracked`/`_amde_test_buf_tracker` exports `view->buf = NULL, view->len = 0` directly to `step_compiled` under `test_cross_version_c_buffer_release_symmetry` (`status == 0`, `stats() == (1, 1, 0)`).
  - `test_direct_algir_core_ctypes_alignment_overlap_and_null_code_contract` calls `amde_algir_step(NULL, 0, 0, 0, ...)` directly (`rc == 0`, exact SGD update).
  - Standalone ASan + UBSan + `-fsanitize=pointer-overflow` (`-O0`, `-O1`, `-O2`) verified both `total_instrs == 0` with `code_ptr == NULL` and non-empty `n_v=1`/`n_d=1` slices cleanly.

---

## 8. Raw `_algir_core.so` Alignment & Overlap Contract

- **Single-Source Portable ISO C99 Alignment Probe (`algir_core.c`):** Moved `struct amde_double_align_probe { char pad; double val; }; #define AMDE_DOUBLE_ALIGN (offsetof(struct amde_double_align_probe, val))` into `algir_core.c` (using strict `<stddef.h>`), removed duplicate definition from `algir_kernel.c`, exported `AMDE_API int amde_algir_double_align(void)`, and replaced hardcoded `% 8` in `src/amde/v6/backends.py` with `_NATIVE_DOUBLE_ALIGN = ctypes.alignment(ctypes.c_double)`.
- **ABI-Safe Core Boundary Validation:** `amde_algir_step` accepts the 10 math buffers as `void *` (identical C ABI to `double *`, eliminating C entry-point misalignment UB) and enforces `((uintptr_t)all_bufs[bi] % (uintptr_t)AMDE_DOUBLE_ALIGN) != 0 -> return -1` **before** overlap checks or casting to `double *`.
- **Both Boundaries Now Reject Misaligned Pointers Safely:** Raw `_algir_core` `ctypes` callers and CPython `algir_kernel.c` callers both enforce the same host `AMDE_DOUBLE_ALIGN` + pairwise non-overlap contract (documented in `test_direct_algir_core_ctypes_alignment_overlap_and_null_code_contract`: misaligned input `g` returns `-1`, misaligned output `ox` returns `-1`, partial overlap returns `-1`, zero UBSan aborts even at `-O0`/`-O1`/`-O2`).

---

## 9. C99 Test Results (Python 3.12.15 Linux x86_64)

- **Strict Compiler Checks (`python-zig cc`, Clang 22.1.8):**
  - `algir_core.c` (`-O2 -std=c99 -Wall -Wextra -Werror -pedantic -Wsign-compare -Wtype-limits -Wshadow`): **PASS (`0` warnings)**.
  - `algir_kernel.c` (`-O2 -std=c99 -Wall -Wextra -Werror -pedantic -Wsign-compare -Wtype-limits -Wshadow`): **PASS (`0` warnings)**.
- **Editable / Source Build (`AMDE_REQUIRE_C99_NATIVE=1`):** `tests.unit.test_v7_c99_buffer_safety`: **`14/14 PASS` (`0` failed, `0` skipped, `6.280s`)**.
- **Non-Editable Wheel Build (`AMDE_REQUIRE_C99_NATIVE=1`):** `test_v7_c99_buffer_safety.py`: **`14/14 PASS` (`0` failed, `0` skipped, `6.159s`)**.
- **Fail-Closed C Tracker Negative Test:** With `Python.h` hidden under `AMDE_REQUIRE_C99_NATIVE=1`, `test_cross_version_c_buffer_release_symmetry` errored loudly with `RuntimeError` (`0` skips).

---

## 10. V6 Compatibility Results (Pre-Version-Governance Commit)

Executed against the isolated compiled C99 build (`/tmp/closure_src_*`, `AMDE_REQUIRE_C99_NATIVE=1`):
- **`tests.unit.test_v6_adaptive_dispatch`:** **`10/10 PASS`**
- **`tests.unit.test_v6_hardware_detection`:** **`6/6 PASS`**
- **`9` V6 Optimizer Baselines × `6` 1D/2D Shapes:** **`54/54 PASS`** across both `cpython_ext` and `ctypes_cdll` (`atol=1e-12`).
- **`tests.unit.test_v6_foundation`:** `22 passed, 1 skipped ('PyTorch is optional'), 1 failed` — isolated pre-existing version assertion failure at `tests/unit/test_v6_foundation.py:432` (`'7.0.0a1' != '6.0.0'`), resolved in the separate follow-up commit (Section 12).

---

## 11. Sanitizer Results

- **Tooling Scope Note:** ASan ran in a **standalone C harness** against `algir_core.c` (host CPython 3.12 is uninstrumented). UBSan ran **both** standalone (`-O0`, `-O1`, `-O2`, including `-fsanitize=pointer-overflow`) AND **live inside CPython 3.12** (`_algir_native` built with `-O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all`). MemorySanitizer (`MSan`) and Valgrind are unavailable on the host.
- **Standalone C Harness (`-O1` ASan+UBSan, `-O2` UBSan, `-O0` ASan+UBSan+`pointer-overflow`):** All 3 binaries exited `0` (`CLOSURE_STANDALONE_SANITIZER_ALL_OK`), including direct misaligned `g`/`ox` (`-1`), `NULL` `code_ptr` (`0`), `n_v=1`/`n_d=1` (`0`), stack/heap scratch, `0x41` heap spray, `OP_CONST` vec, fixed reg overwrite, partial overlap, and `NaN`.
- **Live CPython UBSan Extension:** `AMDE_REQUIRE_C99_NATIVE=1` `unittest tests.unit.test_v7_c99_buffer_safety -v` -> **`14/14 PASS` (`6.161s`, `0` skipped, `0` UBSan errors)**.

---

## 12. Version-Governance Follow-Up Reference (Separate Commit)

Audited all remaining `"6.0.0"` assertions in `tests/`:
1. **`tests/unit/test_web_data_integrity.py:91, 111`:** Asserts `"version": "6.0.0"` on frozen historical precomputed V6.0.0 JSON fixtures (`web/data/demo_runs.json` and `web/data/arena_display.json`). **Intentionally preserved untouched** — those are sealed V6.0.0 execution snapshots, not live distribution metadata.
2. **`tests/unit/test_v6_foundation.py:432`:** Executes live `amde.v6.cli.main(["info", "--json"])`, which intentionally reports the unified package distribution version `amde.__version__` (`"7.0.0a1"`), while asserting hardcoded `"6.0.0"`. Resolved in a **separate follow-up commit** updating `test_v6_foundation.py:432` to assert `amde.__version__` (matching `test_amde4_hardening_regressions.py` and `test_v5_1_1_ci_repair.py`) and including `tests/unit/test_v6_foundation.py` in `.github/workflows/v7-rust-acr.yml`.

---

## 13. Remaining Risks & Readiness Verdict

- **Pending Remote CI Matrix Execution:** Python `3.10`, `3.11`, and macOS/Windows native builds + C buffer tracker runs are configured in `.github/workflows/v7-rust-acr.yml` (`AMDE_REQUIRE_C99_NATIVE=1`), **pending** remote GitHub Actions execution once the branch is pushed.
- **Host Limitations:** Python 3.10/3.11, macOS, Windows MSVC, MSan, Valgrind, and ASan-built CPython are unavailable locally.

> **Verdict:** **`CRIT_02_READY_FOR_FINAL_INDEPENDENT_AUDIT`**
