# FK-V75-EGRAPH-FFI — Single-program JSON E-Graph FFI overhead made Rust slower than Python (0.96x)

- **Category:** `performance-regressions`
- **Evidence Class:** `EXPECTED_LIMITATION`
- **Lifecycle State:** `CLOSED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `rust/amde_v75_core, src/amde_v75/ir.py` / `v7.5.0-foundation-freeze (35921bf)`
- **First Known Commit / Run:** `35921bf`
- **Environment:** Linux WSL2 x86_64 Python 3.14.4 + Rust core
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Rust native E-Graph outperforms Python evaluator.
- **Observed:** egraph_500_rs_ms=48.07 ms vs egraph_500_py_ms=46.33 ms (0.96x).

## Root Cause
Per-call JSON serialization across the PyO3 FFI boundary dominated small single-program AST evaluation.

## Resolution
Added batch benchmark/API in b20b3ea (batch size 1 e2e 1.44x, batch size 8 e2e 2.25x, excl py ser 4.44x).

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_v75_foundation.py::test_python_vs_rust_bitwise_differential_and_233_floats`
- **Prevention Rule:** `null`
- **AGKTI Reference:** `null`
